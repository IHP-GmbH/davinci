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
"""The C++ route's distance checks and net extraction on the GPU, where the GPU is faster.

THE NET EXTRACTION (``davinci.cppnets``, the C++ kernel
``_kernel.net_components``) asks :func:`nets_request` before each call: on
a run that may use the device, whose stack holds at least :func:`nets_min_rings` rings, the
kernel runs its joins on the same device lane (the stack uploaded once, each
join's ring pairs found on the device, the unions on the host) and leaves
the few pairs too costly for the device to its own exact code -- the labels
are the CPU kernel's (``testing/unit/test_cppnetlane.py``).

WHICH RUNS. A run may use the device unless ``settings.device`` is
``"cpu"`` or ``settings.gpu`` is ``"off"`` (:func:`uses_device`); the
defaults, ``"auto"`` and ``"auto"``, may. Such a run answers every
command on the C++ route, on the host, as a CPU run does. The distance checks of one layer against itself
(``space``, ``isolated``: the "self" pool) are the exception, above a
size: the route prepares their merged operand as it always does
(``_cppchecks``), and when it holds at least
``settings.gpu_distance_min_edges`` edges the C++ kernels hand the check
to their DEVICE LANE (``src/kernel/checks/lane/lane.hpp``): fused
OpenCL kernels built at run time for the GPU, called from C++ with the
very edges the CPU kernels read -- the candidate search, the pair rules
and the shielding in three launches. The lane answers every subject
polygon it can decide exactly and hands the rest back to the CPU kernels
in the same call, so the answer is the CPU kernels' rows as a set
(``testing/unit/test_cppgpu.py``, ``testing/unit/test_cpplane.py``).

WHERE THE LANE DOES NOT ANSWER, the CPU kernels do, in the same call,
and the call is counted (:func:`fallback_counts`): a two-layer or
own-polygon check (not on the lane yet), a machine without an OpenCL
GPU, a coordinate past +-2**29 (the window the lane's integer products
are proven inside; every coordinate of an int64 run lies past it), a
check over the device budget.

THE LIBRARY IS OPENED AT RUN TIME: the OpenCL loader (``libOpenCL.so.1``)
and whatever device driver it finds -- any vendor's GPU with OpenCL 1.2
and 64-bit floating point. Nothing is linked and no Python GPU package is
involved, so the engine installs and runs without them; the first device
check of a process builds the kernels once, or loads the binary an
earlier process cached (:func:`lane_ready`).

WHY A THRESHOLD. The edges cross the bus and the launches have fixed
costs per call; a small check is faster on the CPU. The threshold is a
setting so a measurement on the target machine can place it
(``settings.gpu_distance_min_edges``; ``davinci/settings.py`` holds its default).
"""
from __future__ import annotations

from davinci import _kernel

__all__ = ["asks_for_device", "device_counts", "device_pairs", "fallback_counts",
           "lane_ready", "lane_request", "net_check_budget", "nets_min_rings", "nets_request",
           "note_nets", "pass_enclosed", "pass_space", "uses_device", "wants_device"]

#: Per-interpreter owner of the lane setup guard and completion counts.
_POLICY = _kernel._LanePolicy()


def uses_device():
    """Whether this run may put work on the device lane.

    Returns
    -------
    bool
        True unless ``settings.device`` is ``"cpu"`` or ``settings.gpu``
        is ``"off"``: either keeps every command on the host and opens no
        device library. The defaults (``"auto"`` and ``"auto"``) may use the
        device; the lane then answers on it only the calls the machine's
        measurements predict it wins.
    """
    from davinci.settings import settings

    return settings.device != "cpu" and settings.gpu != "off"


def asks_for_device():
    """Whether this run asks for the device rather than merely allowing it.

    Returns
    -------
    bool
        True for ``settings.device = "gpu"`` or ``settings.gpu = "on"``:
        such a run without a usable device says so once in the log (a
        warning); an ``"auto"`` run says it at debug level only.
    """
    from davinci.settings import settings

    return settings.device == "gpu" or settings.gpu == "on"


def device_counts():
    """How many distance calls of this process the device lane answered.

    Returns
    -------
    dict
        ``{command: calls}``.
    """
    return _POLICY.counts(True)


def fallback_counts():
    """How many calls asked of the device the CPU kernels answered.

    Returns
    -------
    dict
        ``{command: calls}``.
    """
    return _POLICY.counts(False)


def operand_edges(mine, theirs):
    """The edges a distance check reads: both merged operands' ring edges.

    Parameters
    ----------
    mine : davinci._kernel.Region
        The merged receiver.
    theirs : davinci._kernel.Region or None
        The merged other layer of a two-layer check.

    Returns
    -------
    int
        Their vertex count, which is their edge count (every ring closes).
    """
    return _POLICY.operand_edges(mine, theirs)


def lane_ready(op=None):
    """Whether this process has a lane eligible for native per-call admission.

    Parameters
    ----------
    op : str or None, optional
        "space", "nets", or either operation when omitted.

    Returns
    -------
    bool
        True for a configured test lane or usable cached measurements.
        Automatic setup does not open a driver: native per-call payback decides
        when to open it. The reason otherwise is logged once.

    Notes
    -----
    A CPU OpenCL device is not chosen here: it runs on the very cores
    the C++ kernels use, and is slower than they are. The tests, which
    run the kernels on such a device on purpose, set the lane up
    themselves first (``_kernel.lane_configure(allow_cpu_device=True)``);
    ``DAVINCI_OPENCL_ANY_DEVICE=1`` does the same for a whole run, so a
    deck can be checked with the lane's answers on a machine without a GPU.

    An automatic run reads the evidence measured for this engine build;
    where the machine has an OpenCL GPU that was never measured for it, the
    first setup measures it (:func:`_measure_once`).

    THE SWITCH HOLDS FOR EVERY CALLER. On a run that keeps every command
    on the host (:func:`uses_device` False: ``settings.device = "cpu"`` or
    ``settings.gpu = "off"``) there is no automatic setup: no device
    evidence is read, no measuring child is started, nothing is said, and
    the setup is not spent, so a later part of the process that may use
    the device still sets the lane up once. The product's callers ask
    :func:`uses_device` first; this covers the direct ones (a test, a
    benchmark). A lane configured EXPLICITLY in the process -- a test's
    ``_kernel.lane_configure(...)``, a calibration -- was asked for on
    purpose and is still reported.
    """
    if uses_device() and _POLICY.begin_setup():
        _set_up_lane()
    return _kernel.lane_ready(op)


#: The automatic setup's reason when no device was ever measured for this
#: engine build (``kNoDeviceEvidence``, ``src/kernel/checks/lane/choice.hpp``).
NO_DEVICE_EVIDENCE = "no device evidence for this engine build"

#: A measurement that takes longer is hung: a whole calibration is seconds.
_MEASURE_TIMEOUT_S = 900

#: The child process that measures: the lane configured explicitly, which
#: calibrates every OpenCL GPU against the CPU and caches the evidence.
_MEASURE = ("import sys\n"
            "from davinci import _kernel\n"
            "_kernel.lane_configure(False, selector=sys.argv[1], threads=int(sys.argv[2]),"
            " deferred=False)\n")


def _set_up_lane():
    """Configure this process's lane once, and say once how it went.

    Returns
    -------
    None
        The lane is configured; the log says why it is off when it is.

    Notes
    -----
    The device is measured against the CPU team this process's work runs on
    (a table worker's share, ``settings.threads``): the choice and its cache
    key are that team's.
    """
    import logging
    import os

    from davinci._runcontext import resolve_threads
    from davinci.settings import settings

    selector = None
    if "DAVINCI_OPENCL_DEVICE" not in os.environ and settings.gpu_devices:
        selector = _lane_selector(settings.gpu_devices)
    explicit = os.environ.get("DAVINCI_OPENCL_ANY_DEVICE") == "1"
    deferred = not explicit and os.environ.get("DAVINCI_OPENCL_RECALIBRATE") != "1"
    threads = resolve_threads()
    forced = _kernel.lane_forced_device(asks_for_device())
    ready, reason = _kernel.lane_configure(explicit, selector=selector, threads=threads,
                                           deferred=deferred)
    if deferred and not ready and NO_DEVICE_EVIDENCE in reason:
        ready, reason = _measure_once(selector, threads, (ready, reason))
    log = logging.getLogger("davinci")
    log.info("%s", _kernel.lane_choice().rstrip())
    if ready and forced:
        log.info("device lane eligible; the run asks for the device: every eligible call goes to it")
    elif ready:
        log.info("device lane eligible; native measured payback controls opening")
    elif asks_for_device():
        # A GPU RUN WITHOUT A USABLE DEVICE still answers every check
        # (on the host), so it is a warning, said once, not an error
        log.warning('settings.device = "%s", settings.gpu = "%s" but the OpenCL '
                    "device lane is off (%s): the C++ route computes on the host",
                    settings.device, settings.gpu, reason)
    else:
        log.debug("the OpenCL device lane is off: %s", reason)


def _measure_once(selector, threads, first):
    """Measure the machine's GPU for this engine build once, in a child process.

    Parameters
    ----------
    selector : str or None
        The lane's device selector; None reads ``DAVINCI_OPENCL_DEVICE``.
    threads : int
        The CPU team the device is measured beside.
    first : tuple
        ``(ready, reason)`` of the automatic setup before any measurement.

    Returns
    -------
    tuple
        ``(ready, reason)`` of the automatic setup after the measurement, or
        without one where the machine has no OpenCL GPU, the lane's cache is
        off (``DAVINCI_OPENCL_CACHE=""``) or this build's measurement failed.

    Notes
    -----
    IN A CHILD PROCESS because measuring opens the OpenCL driver, and a
    process that has opened it cannot pass a working lane to the table
    workers it forks later: this process stays driver-free and reads the
    evidence the child cached. UNDER A LOCK in the lane's cache folder, so
    the workers of one run measure once between them (each reads the
    evidence again once it holds the lock). A measurement that left no
    evidence is remembered for this engine build, so a run does not pay
    for it again in every process.
    """
    import fcntl
    import os

    folder = _lane_cache_folder()
    marker = os.path.join(folder, "lane-measure-failed-" + _build_identity()) if folder else ""
    if not folder or os.path.exists(marker) or not _machine_has_gpu():
        return first
    os.makedirs(folder, mode=0o700, exist_ok=True)
    with open(os.path.join(folder, "lane-measure.lock"), "a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready, reason = _kernel.lane_configure(False, selector=selector, threads=threads, deferred=True)
        if ready or NO_DEVICE_EVIDENCE not in reason or os.path.exists(marker):
            return ready, reason
        _run_measurement(selector, threads)
        ready, reason = _kernel.lane_configure(False, selector=selector, threads=threads, deferred=True)
        if NO_DEVICE_EVIDENCE in reason:
            with open(marker, "w", encoding="utf-8"):
                pass
    return ready, reason


def _run_measurement(selector, threads):
    """Run the measuring child; a child that fails or hangs only leaves no evidence.

    Parameters
    ----------
    selector : str or None
        The lane's device selector; None reads ``DAVINCI_OPENCL_DEVICE``.
    threads : int
        The CPU team the device is measured beside.
    """
    import os
    import subprocess
    import sys

    given = os.environ.get("DAVINCI_OPENCL_DEVICE", "") if selector is None else selector
    try:
        subprocess.run([sys.executable, "-c", _MEASURE, given, str(threads)],
                       capture_output=True, timeout=_MEASURE_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        pass


def _lane_cache_folder():
    """The lane's cache folder, resolved as the C++ lane resolves it.

    Returns
    -------
    str
        ``DAVINCI_OPENCL_CACHE`` (empty: the cache is off), else
        ``$XDG_CACHE_HOME/davinci/opencl``, else ``~/.cache/davinci/opencl``
        (``cache_directory`` in ``src/kernel/checks/lane/driver.cpp``); empty
        when none can be formed.
    """
    import os

    named = os.environ.get("DAVINCI_OPENCL_CACHE")
    if named is not None:
        return named
    if os.environ.get("XDG_CACHE_HOME"):
        return os.path.join(os.environ["XDG_CACHE_HOME"], "davinci", "opencl")
    if os.environ.get("HOME"):
        return os.path.join(os.environ["HOME"], ".cache", "davinci", "opencl")
    return ""


def _build_identity():
    """A short identity of the loaded engine build: its extension's path, size and time.

    Returns
    -------
    str
        16 hex digits.
    """
    import hashlib
    import os

    st = os.stat(_kernel.__file__)
    text = f"{os.path.realpath(_kernel.__file__)}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _machine_has_gpu():
    """Whether the machine probe lists a GPU that a device route reaches (OpenCL or CUDA).

    Returns
    -------
    bool
        False also where the probe cannot run.
    """
    from davinci import machine

    try:
        devices = machine.probe(accelerators=True, calibrate=False).devices
    except Exception:  # pylint: disable=broad-exception-caught  # the probe is information only
        return False
    return any(str(d.get("kind", "")) in ("dgpu", "gpu", "igpu")
               and any(str(view).startswith(("opencl:", "cuda:")) for view in d.get("views", ()))
               for d in devices)  # loop-ok: the machine's few devices


def _lane_selector(devices, resolve=None):
    """The OpenCL lane's selector for ``settings.gpu_devices``.

    Parameters
    ----------
    devices : tuple of str
        The setting's selectors: a probe listing index (``"0"``), a PCI key
        (``"pci:0000:01:00.0"``), an API view (``"opencl:1.0"``,
        ``"cuda:0"``), the lane's own ``<platform>:<device>`` indices
        (``"0:0"``) or a part of a device's name (``"5070"``).
    resolve : callable, optional
        ``resolve(token) -> list of PCI keys``: the physical devices a
        listing index or an API view names, as the machine probe's budget
        reads the setting (:func:`_probe_keys`, the default).

    Returns
    -------
    str or None
        The selectors the lane understands, comma-separated: PCI keys,
        ``<platform>:<device>`` indices and names as given, an OpenCL view
        ``opencl:<p>.<d>`` as ``<p>:<d>``, a listing index (one or two
        digits) or another API's view as the PCI keys the probe resolves
        it to. None only when the setting is empty. A restriction is never
        widened: a token nothing resolves is passed as
        ``unresolved:<token>``, which names no device, so the lane reports
        the selector and stays off rather than measuring every device.
    """
    resolver = resolve or _probe_keys
    return _kernel._device_lane_selector(devices, resolver, resolver is _NATIVE_PROBE_KEYS)


def _probe_keys(token):
    """The PCI keys of the devices one ``settings.gpu_devices`` token selects.

    Parameters
    ----------
    token : str
        A probe listing index or an API view.

    Returns
    -------
    list of str
        The ``pci:...`` keys of the usable devices the machine probe's
        budget selects with that token alone; empty when it selects none
        or the probe cannot run.
    """
    return _kernel._device_probe_keys(token)


_NATIVE_PROBE_KEYS = _probe_keys


def wants_device(mine, theirs, pool="self"):
    """Whether this distance check is asked of the device.

    Parameters
    ----------
    mine : davinci._kernel.Region
        The merged receiver, as the route prepared it.
    theirs : davinci._kernel.Region or None
        The merged other layer of a two-layer check.
    pool : str, optional
        The check's pool (``DistancePlan.pool``): ``"self"`` is the one
        the lane answers.

    Returns
    -------
    bool
        True on a run that may use the device (:func:`uses_device`), when
        the operands hold at least ``settings.gpu_distance_min_edges`` edges
        and either the lane has a device or the check is one it does not
        take (a two-layer or own-polygon check: :func:`device_pairs` counts
        it as answered on the host).

    Notes
    -----
    FREE ON A CPU RUN: the device question is answered before anything
    is counted or loaded, and the count itself is one pass over the
    rings, no allocation. A check the lane does not take never sets the
    device up (that costs a few tenths of a second and the driver's
    memory), so a process whose large checks are all two-layer does not
    pay it.
    """
    from davinci.settings import settings

    threshold = settings.gpu_distance_min_edges
    if threshold is None or not uses_device():
        return False
    return _POLICY.wants_device(mine, theirs, pool, threshold, lane_ready)


def lane_request(edges):
    """The lane options of a check that runs its own C++ problems, or zeros.

    The hierarchical pass (``davinci._cpphier``) answers a ``space`` as many
    problems -- every cell's own shapes in its contexts -- of very mixed
    size, in one C++ call with one set of options. On a GPU run with a
    threshold it hands that call the lane's budget and the threshold, and
    the C++ kernels send each problem of at least that many edges to the
    lane, keeping the others on the host.

    Parameters
    ----------
    edges : int
        The pass's stored edges, all cells together: a pass with fewer than
        the threshold has no problem the lane would take, and asks nothing
        of the device -- so a process whose checks are all small never
        opens it (setting the device up costs a few tenths of a second and
        the driver's memory).

    Returns
    -------
    tuple
        ``(lane_budget, lane_min_edges)``: ``(0, 0)`` on a run that keeps
        every command on the host (:func:`uses_device`), without a
        threshold, for a pass too small, or without a lane in this process.
    """
    from davinci.settings import settings

    threshold = settings.gpu_distance_min_edges
    if threshold is None or not uses_device():
        return 0, 0
    return _POLICY.request(edges, threshold, False, lane_ready, _budget_bytes)


def pass_space(hp, call, edges):
    """``space`` on a hierarchical pass, its large problems on the lane.

    Parameters
    ----------
    hp : davinci._kernel.HierTwoLayer
        The pass, built with partners.
    call : tuple
        ``HierTwoLayer.space``'s positional arguments.
    edges : int
        The pass's stored edges (:func:`lane_request`).

    Returns
    -------
    tuple
        ``HierTwoLayer.space``'s answer: on a GPU run with a threshold the
        problems of at least that many edges answered on the device lane,
        the others on the host -- the same pairs either way. A call the
        lane answered any problem of is counted (:func:`device_counts`).
    """
    return _POLICY.pass_space(hp, call, lane_request(edges))


def pass_enclosed(hp, call, edges):
    """``enclosed`` on a hierarchical pass, its large problems on the lane.

    Parameters
    ----------
    hp : davinci._kernel.HierTwoLayer
        The pass, built without partners.
    call : tuple
        ``HierTwoLayer.enclosed``'s positional arguments.
    edges : int
        The pass's stored edges, both layers' (:func:`lane_request`).

    Returns
    -------
    tuple
        ``HierTwoLayer.enclosed``'s answer: on a GPU run with a threshold
        the problems of at least that many edges answered on the device
        lane as two-layer checks, the others on the host -- the same pairs
        either way. A call the lane answered any problem of is counted
        (:func:`device_counts`).
    """
    return _POLICY.pass_enclosed(hp, call, lane_request(edges))


def _call_arguments(method, args, kwargs):
    """Expand a foreign positional iterable with the interpreter's call diagnostics.

    Parameters
    ----------
    method, args, kwargs : object
        The bound command, its positional iterable, and its keyword mapping.
    """
    return method(*args, **kwargs)


#: Optional user restriction; native measured payback decides the default crossover.
GPU_NETS_MIN_RINGS = 0


def nets_min_rings():
    """The net extraction's device threshold of this process.

    Returns
    -------
    int or None
        ``DAVINCI_GPU_NETS_MIN_RINGS`` (a count, or ``none`` to keep every
        extraction on the host) when set, else :data:`GPU_NETS_MIN_RINGS`.

    Raises
    ------
    ValueError
        For a value that is neither a non-negative count nor ``none``.
    """
    import os

    given = os.environ.get("DAVINCI_GPU_NETS_MIN_RINGS")
    if given is None:
        return GPU_NETS_MIN_RINGS
    if given.strip().lower() == "none":
        return None
    if not given.strip().isdigit():
        raise ValueError(f"DAVINCI_GPU_NETS_MIN_RINGS must be a non-negative count or 'none', got {given!r}")
    return int(given)


def nets_request(rings):
    """The lane options of one net extraction, or zeros.

    Parameters
    ----------
    rings : int
        The extraction's rings, every layer together.

    Returns
    -------
    tuple
        ``(lane_budget, lane_min_rings)`` for ``_kernel.net_components``:
        on a run that may use the device (:func:`uses_device`), from
        :func:`nets_min_rings` rings up and with a lane in this process;
        ``(0, 0)`` otherwise -- a CPU run never opens the device, nor does
        a run whose extractions are all small.
    """
    if not uses_device():
        return 0, 0
    return _POLICY.request(rings, nets_min_rings(), True, lane_ready, _budget_bytes)


#: The fewest rings (receiver and argument together) a relation offers the
#: device: the nets' smallest device join (``NetLaneOptions::min_join_rings``,
#: ``Region.interacting_device``'s ``min_join``).
RELATIONS_MIN_JOIN_RINGS = 16384


def relations_request(rings):
    """The lane options of one ``interacting`` selection, or zeros.

    Parameters
    ----------
    rings : int
        The rings of the receiver and the argument together.

    Returns
    -------
    tuple
        ``(lane_budget, lane_min_rings)`` for ``Region.interacting_device``:
        the selection's polygon pairs are the nets' device join, so it is
        offered as a net extraction of that many rings is
        (:func:`nets_request`); the native side then also asks
        ``checks::lane::relations_taken`` and the lane's admission.
        ``(0, 0)`` below :data:`RELATIONS_MIN_JOIN_RINGS`, before the lane
        is asked at all: a join that small never runs on the device, so it
        sets no lane up in the process.
    """
    if rings < RELATIONS_MIN_JOIN_RINGS:
        return 0, 0
    return nets_request(rings)


def note_nets(stats):
    """Count one net extraction the device lane answered joins of.

    Parameters
    ----------
    stats : dict
        ``_kernel.net_components``'s statistics.
    """
    _POLICY.note_nets(stats)


def _budget_bytes():
    """The host bytes one lane call may pin.

    Returns
    -------
    int
        Half the host memory free to this process (the machine's and its
        cgroup's, the tighter), at least 64 MiB: the lane pins two
        transfer buffers of 16 MiB in host memory, whatever the check's
        size (the C++ side refuses a budget below their 32 MiB). Its
        device memory is bounded on the C++ side by three quarters of the
        device's own, shared by the processes holding the card, and by
        ``settings.max_gpu_memory_gb`` when set (handed to the lane here,
        at each request -- as is whether the run ASKS for the device,
        :func:`asks_for_device`: then the lane takes every eligible call
        whatever its measured costs predict, ``_kernel.lane_forced_device``).

    Notes
    -----
    NO GPU PACKAGE: the reading is two ``sysconf`` values and the
    cgroup's two files, so a GPU run sets the lane's budget without
    importing one.
    """
    from davinci.host import host_free_bytes
    from davinci.settings import settings

    ceiling = settings.max_gpu_memory_gb
    _kernel.lane_device_budget(0 if ceiling is None else int(ceiling * (1 << 30)))
    _kernel.lane_forced_device(asks_for_device())
    return _kernel._lane_budget_bytes(host_free_bytes())


def device_pairs(where, plan, mine, theirs, wide):
    """One distance check of the route, offered to the device lane.

    Parameters
    ----------
    where : str
        The command, as counted.
    plan : davinci._cppchecks.DistancePlan
        The route's reading of the call (``plan_distance_check``).
    mine : davinci._kernel.Region
        The merged receiver the route prepared.
    theirs : davinci._kernel.Region or None
        The merged other layer of a two-layer check.
    wide : bool
        int64 columns (an int64 run), else int32.

    Returns
    -------
    numpy.ndarray or None
        ``(8, pairs)`` at the run's width, on the host: the columns
        ``Region.distance_pairs`` answers, as a set -- the lane's for the
        subjects it decided, the CPU kernels' for the rest. None when the
        check is not one the lane takes (a two-layer or own-polygon pool,
        or no lane in this process): the caller answers in C++ then.
        Either way a call the lane did not answer is counted
        (:func:`fallback_counts`).

    Notes
    -----
    ONE CALL ANSWERS: when the lane declines inside the kernels (outside
    its window, over the budget, a device error) the CPU kernels answer
    in the same call, so nothing is computed twice. Native lane admission
    (``lane::run_self_check``) also declines every ``whole_edges`` check:
    whole-edge markers can reach beyond a hollow subject's near-edge pool,
    so the CPU pipeline must choose their shields. This applies with or
    without a rectangle filter and is counted as a fallback. The native
    rectangle mask filters the combined lane and CPU rows before output
    assembly.
    """
    return _POLICY.device_pairs(where, plan, mine, theirs, wide, lane_ready, _budget_bytes, False)


def _route_device_pairs(where, plan, mine, theirs, wide):
    """Offer the flat route's check and transfer its native marker allocation.

    Returns
    -------
    davinci._kernel.PairRows or None
        The owned result for layer registration, or None on host fallback.
    """
    return _POLICY.device_pairs(where, plan, mine, theirs, wide, lane_ready, _budget_bytes, True)


def net_check_budget(mine, theirs, plan):
    """The host bytes a net-constrained check offers the device lane, or 0.

    Parameters
    ----------
    mine, theirs : davinci._kernel.Region
        The merged receiver and the merged other layer of a two-layer
        check (None for one layer), each polygon with its net.
    plan : davinci._cppchecks.DistancePlan
        The route's reading of the call, its ``net_match`` set.

    Returns
    -------
    int
        The lane's budget (:func:`lane_request`'s) on a run that may use the
        device, for a positive check of at least
        ``settings.gpu_distance_min_edges`` edges whose kind the lane takes
        in this process (``_kernel.lane_net_checks_taken``) on a lane that
        is ready; else 0, and the C++ kernels answer alone.

    Notes
    -----
    NOTHING OPENS THE DEVICE FOR A CHECK IT WILL NOT TAKE: the taken
    question comes before the lane is set up, so a run that keeps these
    checks on the CPU pays no device context for them.
    """
    from davinci.settings import settings

    threshold = settings.gpu_distance_min_edges
    if threshold is None or plan.negative or not uses_device():
        return 0
    if not _kernel.lane_net_checks_taken(theirs is not None):
        return 0
    if _POLICY.operand_edges(mine, theirs) < threshold or not lane_ready("space"):
        return 0
    return _budget_bytes()
