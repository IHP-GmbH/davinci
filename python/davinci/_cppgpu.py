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
a GPU run whose stack holds at least :func:`nets_min_rings` rings, the
kernel runs its joins on the same device lane (the stack uploaded once, each
join's ring pairs found on the device, the unions on the host) and leaves
the few pairs too costly for the device to its own exact code -- the labels
are the CPU kernel's (``testing/unit/test_cppnetlane.py``).

WHAT IT DOES. A GPU run (``settings.device = "gpu"``) answers every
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
(``settings.GPU_DISTANCE_MIN_EDGES`` has the numbers).
"""
from __future__ import annotations

import collections

__all__ = ["device_counts", "device_pairs", "fallback_counts", "lane_ready",
           "lane_request", "nets_min_rings", "nets_request", "note_nets",
           "pass_space", "wants_device"]

#: Per command: the calls the device lane answered.
_ON_DEVICE = collections.Counter()
#: Per command: the calls asked of the device that the CPU kernels answered.
_FELL_BACK = collections.Counter()
#: The process (its pid) that asked the C++ side to set the lane up: a
#: forked child holds its parent's pid here, and the C++ side resets the
#: lanes in a forked child, so the child asks again.
_ASKED = []


def device_counts():
    """How many distance calls of this process the device lane answered.

    Returns
    -------
    dict
        ``{command: calls}``.
    """
    return dict(_ON_DEVICE)


def fallback_counts():
    """How many calls asked of the device the CPU kernels answered.

    Returns
    -------
    dict
        ``{command: calls}``.
    """
    return dict(_FELL_BACK)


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
    edges = mine.vertex_count()
    if theirs is not None:
        edges += theirs.vertex_count()
    return edges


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
    """
    import os

    from davinci import _kernel

    if os.getpid() not in _ASKED:
        import logging

        from davinci.settings import settings

        _ASKED[:] = [os.getpid()]
        selector = None
        if "DAVINCI_OPENCL_DEVICE" not in os.environ and settings.gpu_devices:
            selector = _lane_selector(settings.gpu_devices)
        # the device is measured against the CPU team this process's work
        # runs on (a table worker's share, settings.threads): the choice and
        # its cache key are that team's
        from davinci._runcontext import resolve_threads

        ready, reason = _kernel.lane_configure(
            os.environ.get("DAVINCI_OPENCL_ANY_DEVICE") == "1",
            selector=selector, threads=resolve_threads(),
            deferred=os.environ.get("DAVINCI_OPENCL_ANY_DEVICE") != "1"
            and os.environ.get("DAVINCI_OPENCL_RECALIBRATE") != "1")
        log = logging.getLogger("davinci")
        log.info("%s", _kernel.lane_choice().rstrip())
        if ready:
            log.info("device lane eligible; native measured payback controls opening")
        elif settings.device == "gpu":
            # A GPU RUN WITHOUT A USABLE DEVICE still answers every check
            # (on the host), so it is a warning, said once, not an error
            log.warning('settings.device = "gpu" but the OpenCL device lane '
                        "is off (%s): the C++ route computes on the host", reason)
        else:
            log.debug("the OpenCL device lane is off: %s", reason)
    return _kernel.lane_ready(op)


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
    import re

    resolve = resolve or _probe_keys
    kept = []
    for word in devices:
        token = str(word).strip()
        lowered = token.lower()
        if not token:
            continue
        if re.fullmatch(r"\d+:\d+", token) or lowered.startswith("pci:"):
            kept.append(token)
            continue
        view = re.fullmatch(r"opencl:(\d+)[.:](\d+)", lowered)
        if view:
            kept.append(f"{view.group(1)}:{view.group(2)}")
            continue
        if (token.isdigit() and len(token) <= 2) or ":" in lowered:
            keys = resolve(token)
            kept.extend(keys if keys else [f"unresolved:{token}"])
            continue
        kept.append(token)
    return ",".join(kept) or None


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
    try:
        from davinci import machine

        budget = machine.resources(gpu="on", gpu_devices=(token,))
    except Exception:  # noqa: BLE001 -- an unresolved token keeps the lane off; it never fails the run
        return []
    return [str(d["key"]) for d in budget.usable_devices if str(d.get("key", "")).startswith("pci:")]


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
        True on a run that asks for the gpu, when the operands hold at
        least ``settings.gpu_distance_min_edges`` edges and either the lane
        has a device or the check is one it does not take (a two-layer or
        own-polygon check: :func:`device_pairs` counts it as answered on
        the host).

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
    if threshold is None or settings.device != "gpu":
        return False
    if operand_edges(mine, theirs) < threshold:
        return False
    if theirs is not None or pool != "self":
        return True
    return lane_ready("space")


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
        ``(lane_budget, lane_min_edges)``: ``(0, 0)`` on a CPU run, without
        a threshold, for a pass too small, or without a lane in this
        process.
    """
    from davinci.settings import settings

    threshold = settings.gpu_distance_min_edges
    if threshold is None or settings.device != "gpu" or edges < threshold or not lane_ready("space"):
        return 0, 0
    return _budget_bytes(), max(int(threshold), 1)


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
    from davinci import _kernel

    budget, min_edges = lane_request(edges)
    if budget == 0:
        return hp.space(*call)
    before = _kernel.lane_counters()["calls"]
    answer = hp.space(*call, lane_budget=budget, lane_min_edges=min_edges)
    if _kernel.lane_counters()["calls"] > before:
        _ON_DEVICE["space"] += 1
    return answer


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
        on a GPU run, from :func:`nets_min_rings` rings up and with a lane
        in this process; ``(0, 0)`` otherwise -- a CPU run never opens the
        device, nor does a GPU run whose extractions are all small.
    """
    from davinci.settings import settings

    if settings.device != "gpu":
        return 0, 0
    threshold = nets_min_rings()
    if threshold is None or rings < threshold or rings == 0 or not lane_ready("nets"):
        return 0, 0
    return _budget_bytes(), max(int(threshold), 1)


def note_nets(stats):
    """Count one net extraction the device lane answered joins of.

    Parameters
    ----------
    stats : dict
        ``_kernel.net_components``'s statistics.
    """
    if stats.get("device_joins", 0):
        _ON_DEVICE["nets"] += 1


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
        device's own.

    Notes
    -----
    NO GPU PACKAGE: the reading is two ``sysconf`` values and the
    cgroup's two files, so a GPU run sets the lane's budget without
    importing one.
    """
    from davinci.host import host_free_bytes

    return max(1 << 26, int(host_free_bytes()) // 2)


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
    from davinci import _kernel

    if theirs is not None or plan.pool != "self" or not lane_ready("space"):
        _FELL_BACK[where] += 1
        return None
    before = _kernel.lane_counters()["calls"]
    columns = mine.distance_pairs(
        None, plan.subject_faces, plan.partner_faces, plan.pool, plan.d,
        False, plan.different_polygons, plan.metric, plan.angle,
        plan.zero_distance, plan.min_projection, plan.max_projection,
        plan.shielded, plan.whole_edges, wide,
        lane_budget=_budget_bytes(), rect_modes=plan.rect_modes)
    if _kernel.lane_counters()["calls"] > before:
        _ON_DEVICE[where] += 1
    else:
        _FELL_BACK[where] += 1
    return columns
