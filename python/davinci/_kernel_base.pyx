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
"""The bindings of davinci._kernel outside the pinned-column owner.

One of the Cython modules davinci._kernel is compiled from, linked into
its shared object; davinci._kernel re-exports every name defined here, so
callers keep using davinci._kernel (see davinci/_kernelparts.py).
"""

from cpython.buffer cimport PyBUF_WRITABLE
from cpython.ref cimport PyObject, Py_XDECREF, Py_XINCREF
from cython cimport view
from cython.operator cimport dereference as deref
from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.stdlib cimport free
from libc.string cimport memcpy
from libcpp cimport bool as cppbool
from libcpp.memory cimport shared_ptr, unique_ptr
from libcpp.string cimport string
from libcpp.utility cimport move, pair
from libcpp.vector cimport vector

from davinci._kernel_extern cimport *
from davinci._kernel cimport (CheckedView, ColumnKind, OwnerToken, PlacementSnapshot, ReadColumnSlot,
                              TextColumn, TypedSpan, _CoordinateOverride, _FormattedColumn,
                              _PinnedBuffer, _PinnedColumn, _admit_export, _formatted_column,
                              numpy_column_v1, pinned_column_v1)
from davinci._kernel_p1 cimport *
from davinci._kernel_hierarchy cimport *
from davinci._kernel_net cimport *
from davinci._kernel_p8 cimport *
from davinci._kernel_machine cimport *
from davinci._kernel_layer cimport *
from davinci._kernel_store cimport *
from davinci._kernel_p3 cimport *
from davinci._kernel_p7 cimport *
from davinci._kernel_p2 cimport *
from davinci._kernel_p5 cimport *
from davinci._kernel_hier cimport *
from davinci._kernel_p4 cimport *

import json
import logging
import os

import numpy as np

_LOG = logging.getLogger("davinci")

# Names this module reads that another part of davinci._kernel defines (davinci._kernel
# gives every part every name once all are imported); declared here, nothing runs.
global _column_weakref, _slot_argument

include "_kernel_tables.pxi"


def _clipper_fast_sweep(enabled):
    """The sweep's fast walks on (the default) or upstream's own code; FOR TESTS ONLY.

    The vendored Clipper2's patched walks (patches 0011+) and the upstream
    code they replace are both in the build; this switches every later sweep
    between them, so a test can compare their answers byte for byte. Call it
    while no sweep runs. Returns the setting it replaces.
    """
    return bool(c_set_fast_sweep(bool(enabled)))


def _clipper_sweep_checks(enabled):
    """Check each fast walk's precondition by a full scan at every use; FOR TESTS ONLY.

    Returns the setting it replaces. Violations are counted in
    :func:`_clipper_sweep_counts`.
    """
    return bool(c_set_sweep_checks(bool(enabled)))


def _clipper_sweep_counting(enabled):
    """Let the sweeps' walk counts reach :func:`_clipper_sweep_counts`; FOR TESTS ONLY.

    Off by default: a sweep adds its counts to the process totals only while
    a test counts (this) or checks (:func:`_clipper_sweep_checks`), so a
    production run puts no shared atomic additions on every Clipper2 call.
    Returns the setting it replaces.
    """
    return bool(c_set_sweep_counting(bool(enabled)))


def _clipper_sweep_counts():
    """The sweep's walk counters (while counting or checking); FOR TESTS ONLY.

    Returns
    -------
    dict
        ``insert_steps``: active edges an edge's insertion stepped over;
        ``maxima_pair_steps``: active edges the search for a maximum's pair
        stepped over; ``owner_steps``: owner links the output records'
        cycle check and the horizontal-join pass stepped over;
        ``prev_hot_steps``: active edges the search for the previous hot
        edge stepped over, and edges numbered for its map; ``run_steps``:
        points the horizontal-join pass walked along horizontal runs, and
        points it stamped; ``check_violations``: fast-walk preconditions
        found false while the checks were on.
    """
    cdef c_sweep_counts counts = c_sweep_counts_now()
    return {"insert_steps": counts.insert_steps, "maxima_pair_steps": counts.maxima_pair_steps,
            "owner_steps": counts.owner_steps, "prev_hot_steps": counts.prev_hot_steps,
            "run_steps": counts.run_steps, "check_violations": counts.check_violations}


def set_threads(int n):
    """Set the OpenMP thread count the flat geometry runs at.

    Parameters
    ----------
    n : int
        Threads, at least one.
    """
    if n < 1:
        raise ValueError("set_threads needs at least one thread")
    omp_set_dynamic(0)
    omp_set_num_threads(n)


def max_threads():
    """The OpenMP thread count the next parallel region will use.

    Returns
    -------
    int
        ``omp_get_max_threads()``.
    """
    return omp_get_max_threads()


def trim_memory():
    """Hand freed heap back to the operating system.

    Returns
    -------
    int
        ``malloc_trim``'s answer: 1 if memory was released.
    """
    return malloc_trim(0)


def memory_caches_open():
    """The geometry core's in-memory caches open now.

    Returns
    -------
    int
        Polygon caches, edge caches and the boolean healer's buffers, one
        descriptor each. Together they take at most half of the soft
        ``RLIMIT_NOFILE``; past that, making another raises OSError and
        the route hands the call to the command's interface, which
        refuses it.
    """
    return c_memory_caches_open()


def _box_grid_limit(boxes=None):
    """The most boxes one box index of the bridge holds; FOR TESTS ONLY.

    The rectangle sort of ``&`` / ``-``, the merge's drop of rectangles
    lying inside other rows and the reach of a two-layer check each index
    boxes in a grid of 32-bit offsets, which holds at most 67,108,863 boxes.
    Above that each answers as if it had decided nothing, so the command
    still runs. A test lowers the limit to reach those answers without
    67 M boxes, and restores it afterwards.

    Parameters
    ----------
    boxes : int, optional
        The new limit (capped at the grid's own); None leaves it.

    Returns
    -------
    int
        The limit in force before this call.
    """
    if boxes is None:
        return c_box_grid_limit()
    if boxes < 0:
        raise ValueError("a box limit cannot be negative")
    return c_set_box_grid_limit(boxes)


def _box_grid_wide_index(on=None):
    """Whether a box index gives a long list of its wide boxes a grid of its own; FOR TESTS AND A/B RUNS ONLY.

    A box over 64 cells of a box index is not stamped into its cells; every
    query reads such boxes. When there are more than 64 of them -- the
    merged rows of a standard-cell layout -- they get an index of their
    own, and a query reads only those it meets, in the same order. Off,
    every query reads the whole list (the same answers, more box tests).
    Applies to indexes built after the call.

    Parameters
    ----------
    on : bool, optional
        The new setting; None leaves it.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    if on is None:
        return bool(c_box_grid_wide_index())
    return bool(c_set_box_grid_wide_index(bool(on)))


def _rightward_centre_ray(rightward):
    """Read rectangle centres along the rightward ray; FOR TESTS AND A/B RUNS ONLY.

    The rectangle sorts of ``&`` / ``-`` and of a merge's raw rows place a
    rectangle no edge enters by its centre, counting a polygon's edges along
    the shortest axis ray out of that polygon's box. True switches them back
    to the rightward ray; the verdicts are the same either way.

    Parameters
    ----------
    rightward : bool
        The new setting.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    return c_set_rightward_centre_ray(bool(rightward))


def _staged_shrink(staged):
    """Take large shrinks of rectilinear polygons in steps; FOR TESTS AND A/B RUNS ONLY.

    A shrink by many times a rectilinear polygon's typical width is taken
    as a ladder of smaller shrinks adding up to it (``bridge/sizer.cpp``,
    ``shrink_in_stages``), which is the same point set. False makes every
    shrink one step again.

    Parameters
    ----------
    staged : bool
        The new setting.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    return c_set_staged_shrink(bool(staged))


def _staged_shrinks_taken():
    """How many shrinks this process took in steps; FOR TESTS ONLY.

    Returns
    -------
    int
        The count since the module was loaded.
    """
    return c_staged_shrinks_taken()


def _shrink_batch(polygons):
    """Answer a large shrink in batches of so many polygons; FOR TESTS AND A/B RUNS ONLY.

    A shrink of a merged layer holding more polygons than this is answered
    batch by batch (``bridge/sizer.cpp``, ``shrink_in_batches``): the same
    rows, with the transient memory of one batch's polygons instead of the
    whole layer's. 0 answers every shrink at once.

    Parameters
    ----------
    polygons : int
        The batch size, in polygons; 0 for none.

    Returns
    -------
    int
        The setting in force before this call.
    """
    return c_set_shrink_batch(int(polygons))


def _batched_shrinks_taken():
    """How many shrinks this process answered in batches; FOR TESTS ONLY.

    Returns
    -------
    int
        The count since the module was loaded.
    """
    return c_batched_shrinks_taken()


def _tight_growth_reach(tight):
    """Bound a growth's reach by its corner mode; FOR TESTS AND A/B RUNS ONLY.

    A growth sizes a rectangle as a rectangle when nothing another row's
    answer can reach meets it; another row's reach is taken from its
    corner mode (``bridge/sizer.cpp``, ``growth_reach``), edge by edge.
    False tests every other row's
    whole box grown by the no_limit reach, 11 offsets, as before.

    Parameters
    ----------
    tight : bool
        The new setting.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    return c_set_tight_growth_reach(bool(tight))


def _coalesced_cluster_rings(rings):
    """Set the cluster size the merge coalesces rectangles from; FOR TESTS ONLY.

    The span merge (``Region.from_spans``) joins the rectangles of a cluster
    of 256 rings or more, every one a rectangle, into fewer rectangles of the
    same union before the union runs. A test lowers the size to reach that
    path with a small scene, or raises it past every cluster to merge the
    rectangles as they are, and restores it.

    Parameters
    ----------
    rings : int
        The new size (at least 2).

    Returns
    -------
    int
        The size in force before this call.
    """
    if rings < 2 or rings > 0xFFFFFFFF:
        raise ValueError("a coalescing size is between 2 and 2**32 - 1 rings")
    return c_set_coalesced_cluster_rings(rings)


def _strip_merge_rings(rings):
    """Set the cluster size the merge cuts into strips from; FOR TESTS ONLY.

    The span merge (``Region.from_spans``) unions a cluster of 32,768
    rings or more in vertical strips with exact seams, the strips in
    parallel, and glues the strips' answers along the seams. A test lowers
    the size to reach that path with a small scene, and restores it.

    Parameters
    ----------
    rings : int
        The new size (at least 2).

    Returns
    -------
    int
        The size in force before this call.
    """
    if rings < 2 or rings > 0xFFFFFFFF:
        raise ValueError("a strip merge size is between 2 and 2**32 - 1 rings")
    return c_set_strip_merge_rings(rings)


def _strip_merges_cut():
    """How many clusters the span merge has cut in strips; FOR TESTS ONLY.

    A cluster whose sloped edges leave fewer than four seams is merged in
    bands instead and is not counted, so a test tells the two apart by
    reading this before and after a merge.

    Returns
    -------
    int
        The count since the process began.
    """
    return c_strip_merges_cut()


def _strip_merge_fallbacks():
    """How many clusters the strips could not glue; FOR TESTS ONLY.

    A cluster cut in strips whose seams the glue cannot close into loops
    is merged in bands instead (the safety net) and counted here; no input
    known does so, and the tests assert that this stays unchanged. A run
    reads the same count through :func:`strip_merge_fallback_counts`.

    Returns
    -------
    int
        The count since the process began.
    """
    return c_strip_merge_fallbacks()


def _strip_seam_fault(refuse):
    """Make the strips' glue refuse every cluster; FOR TESTS ONLY.

    So that a test reaches the safety net: each cluster cut in strips is
    then merged in bands instead and counted (``_strip_merge_fallbacks``).

    Parameters
    ----------
    refuse : bool
        True to refuse, False to glue again.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    return c_set_strip_seam_fault(bool(refuse))


cdef void _lane_warning(const string& message) noexcept with gil:
    """Forward one native rejection event to the engine's WARNING logger."""
    _LOG.warning("%s", message.decode(errors="replace"))


c_lane_warning_handler(_lane_warning)


def lane_configure(allow_cpu_device=False, selector=None, threads=0, deferred=False):
    """Set up the distance checks' device lane, once per process.

    Opens the OpenCL library (``libOpenCL.so.1``, at run time), picks a
    device -- a GPU or accelerator; a CPU device only when
    ``allow_cpu_device`` -- and builds the lane's kernels for it (or
    loads the binary an earlier process cached). The first call that
    finds a device decides; later calls return its verdict.

    Parameters
    ----------
    allow_cpu_device : bool, optional
        Accept an OpenCL device that runs on the host's own cores -- the
        tests use it to run the kernels on a machine without a GPU. Never
        faster than the C++ kernels, so a run does not ask for it.
    selector : str or None, optional
        Comma-separated indices, PCI addresses or name substrings. None
        reads DAVINCI_OPENCL_DEVICE; an empty string requests AUTO.
    threads : int, optional
        CPU calibration team; zero uses the OpenMP default.

    deferred : bool, optional
        Read cached measured costs without loading a driver; calls open only
        when their predicted savings repay start-up. Missing evidence stays CPU.

    Returns
    -------
    tuple
        ``(ready, reason)``: whether the lane is usable, and why not.
    """
    cdef string reason
    cdef cppbool automatic = bool(deferred)
    cdef cppbool allow = bool(allow_cpu_device)
    cdef cppbool ok
    import os
    cdef string selected = str(os.environ.get("DAVINCI_OPENCL_DEVICE", "")
                               if selector is None else selector).encode()
    cdef int team = int(threads)
    with nogil:
        if automatic:
            ok = c_lane_prepare(selected, team, reason)
        else:
            ok = c_lane_configure_ops(allow, selected, team, reason)
    return bool(ok), reason.decode(errors="replace")


def lane_ready(op=None):
    """Whether either lane, or the named space/nets lane, is configured."""
    if op is None:
        return bool(c_lane_ready())
    if op not in ("space", "nets"):
        raise ValueError("op must be 'space', 'nets' or None")
    return bool(c_lane_ready_op(c_space if op == "space" else c_nets))


def lane_device(op=None):
    """The combined device description, or one operation's device/cpu."""
    if op is None:
        return c_lane_device().decode(errors="replace")
    if op not in ("space", "nets"):
        raise ValueError("op must be 'space', 'nets' or None")
    return c_lane_device_op(c_space if op == "space" else c_nets).decode(errors="replace")


def lane_choice():
    """The C++ per-operation choice reasons and measured seconds."""
    return c_lane_choice().decode(errors="replace")


def lane_device_budget(nbytes=None):
    """The device memory the lane may hold on any one device, set or read.

    Parameters
    ----------
    nbytes : int or None, optional
        The cap in bytes (``settings.max_gpu_memory_gb``); 0 lifts it.
        None only reads it.

    Returns
    -------
    int
        The cap now in force; 0 is three quarters of each device's memory.
    """
    if nbytes is not None:
        if nbytes < 0:
            raise ValueError("the device memory cap must be 0 or positive")
        c_lane_set_device_budget(<uint64_t>nbytes)
    return int(c_lane_device_budget())


def lane_forced_device(forced=None):
    """Whether this process's automatic run takes every eligible call on the device, set or read.

    Parameters
    ----------
    forced : bool or None, optional
        True for a run that asks for the device (``settings.device = "gpu"``
        or ``settings.gpu = "on"``): every eligible distance call and net
        join of an automatic run goes to its fastest exact device, whatever
        the measured costs predict, and a measured loss stops nothing. False
        leaves the measured payback in charge (the default). None only reads it.

    Returns
    -------
    bool
        The flag now in force. The memory budgets, the fork rule and the
        rejected (inexact) devices hold either way; an explicit lane
        configuration (a test, a calibration) is untouched.
    """
    if forced is not None:
        c_lane_set_forced_device(<cppbool>bool(forced))
    return bool(c_lane_forced_device())


def lane_device_slots():
    """How many processes of this machine may hold one card at once in automatic runs.

    Returns
    -------
    int
        The machine's processor threads (``DAVINCI_LANE_DEVICE_SLOTS`` in a
        test); the holders share the card's memory.
    """
    return int(c_lane_device_slots())


def lane_net_checks_taken(bint two_layer=False):
    """Whether a net-constrained check may go to the device lane in this process.

    Parameters
    ----------
    two_layer : bool, optional
        A two-layer check, which the two-layer checks' own rule must take
        as well.

    Returns
    -------
    bool
        True where ``DAVINCI_GPU_ROUTE`` names ``net_checks`` (and, for a
        two-layer check, ``two_layer``), in an explicit lane configuration,
        or in an automatic run while they are taken by default
        (``lane::net_checks_taken``); a False asks nothing of the device.
    """
    cdef cppbool taken = c_lane_net_checks_taken()
    if taken and two_layer:
        taken = c_lane_two_layer_taken()
    return bool(taken)


def lane_counters():
    """The device lane's counts since the process began.

    Returns
    -------
    dict
        ``calls`` (checks the lane answered), ``two_layer_calls`` (of
        those, two-layer checks: separation, enclosing, overlap),
        ``own_polygon_calls`` (of those, own-polygon checks: width, notch),
        ``net_check_calls`` (of those, net-constrained checks: ``props_eq``
        / ``props_ne`` between ``nets`` answers), ``declined`` (checks it
        handed to the CPU pipeline whole), ``read_back_failures`` (of
        those, checks the device answered but whose rows could not be
        read back, so the CPU pipeline answered every subject), ``rejected_answers``
        (device answers whose rows failed validation and were recomputed on CPU),
        ``host_subjects`` (subject
        polygons it handed back, summed), ``device_markers`` (markers the
        device kept, summed), ``ordered_records`` (markers of one polygon
        whose shield verdict depended on which part leads, settled on the
        device), ``build_seconds`` (setting the device up and building the
        kernels, or loading their cached binary); for the net extraction's
        joins (:func:`net_components`): ``net_joins`` (joins the device
        answered), ``net_undecided`` (ring pairs of theirs the host decided)
        and ``net_host_queries`` (query rings of theirs the host searched);
        for the tandem (route 4): ``tandem_calls`` (checks answered with the
        CPU pipeline and the device at once) and ``tandem_subjects`` (their
        subjects the CPU pipeline took, summed); for the merges' device work
        (``DAVINCI_GPU_ROUTE`` naming ``clusters``, ``union`` or ``merges``):
        ``merge_cluster_calls`` (box clusterings the device answered),
        ``merge_cluster_boxes`` (their boxes, summed), ``merge_union_calls``
        (coalesced clusters the Manhattan union answered) and
        ``merge_union_declined`` (those it gave back to the CPU's union);
        for the relations (``interacting`` / ``not_interacting`` between
        two merged polygon layers): ``relation_calls`` (selections the
        device answered) and ``relation_pairs`` (their meeting polygon
        pairs, summed).
    """
    cdef CLaneCounters c = c_lane_counters()
    return {"calls": c.calls, "two_layer_calls": c.two_layer_calls,
            "own_polygon_calls": c.own_polygon_calls,
            "net_check_calls": c.net_check_calls,
            "declined": c.declined,
            "read_back_failures": c.read_back_failures,
            "rejected_answers": c.rejected_answers,
            "host_subjects": c.host_subjects,
            "device_markers": c.device_markers,
            "ordered_records": c.ordered_records,
            "build_seconds": c.build_seconds,
            "net_joins": c.net_joins,
            "net_undecided": c.net_undecided,
            "net_host_queries": c.net_host_queries,
            "tandem_calls": c.tandem_calls,
            "tandem_subjects": c.tandem_subjects,
            "merge_cluster_calls": c.merge_cluster_calls,
            "merge_cluster_boxes": c.merge_cluster_boxes,
            "merge_union_calls": c.merge_union_calls,
            "merge_union_declined": c.merge_union_declined,
            "relation_calls": c.relation_calls,
            "relation_pairs": c.relation_pairs}


def machine_probe(*, accelerators=True, calibrate=True,
                  calibrate_cpu_devices=False, cache_mode="cached",
                  cache_dir="", engine_version="", disabled_apis=(),
                  library_overrides=(), fs_root="", affinity_override=0,
                  calibration_bytes=128 << 20):
    """Probe the machine (``src/kernel/machine/machine_profile.hpp``).

    The interpreter lock is released for the whole probe.

    Parameters
    ----------
    accelerators : bool
        Enumerate the accelerators at all; False opens no device loader.
    calibrate : bool
        Measure the calibration (CPU shapes; OpenCL device transfers).
    calibrate_cpu_devices : bool
        Calibrate OpenCL devices that run on the host's cores too.
    cache_mode : str
        ``"cached"``, ``"measure"`` or ``"skip"``.
    cache_dir : str
        The cache directory; ``""`` takes the default.
    engine_version : str
        Part of the hardware fingerprint.
    disabled_apis, library_overrides : sequence of str
        APIs not to touch; ``"<api>=<path>"`` loader overrides.
    fs_root : str
        Where /proc and /sys are read from (tests); ``""`` = the real ones.
    affinity_override : int
        Take this many CPUs as the affinity mask (tests); 0 = the real one.
    calibration_bytes : int
        The size of the calibration's copies and transfers.

    Returns
    -------
    tuple of str
        ``(profile_json, log_line)``.
    """
    cdef CProbeOptions options
    options.accelerators = bool(accelerators)
    options.calibrate = bool(calibrate)
    options.calibrate_cpu_devices = bool(calibrate_cpu_devices)
    options.cache_mode = str(cache_mode).encode()
    options.cache_dir = str(cache_dir).encode()
    options.engine_version = str(engine_version).encode()
    options.disabled_apis = _text_list(disabled_apis)
    options.library_overrides = _text_list(library_overrides)
    options.fs_root = str(fs_root).encode()
    options.affinity_override = int(affinity_override)
    options.calibration_bytes = int(calibration_bytes)
    cdef CMachineProfile profile
    cdef string text
    cdef string line
    with nogil:
        profile = c_probe_machine(options)
        text = c_profile_json(profile)
        line = c_machine_log_line(profile)
    return text.decode(errors="replace"), line.decode(errors="replace")


cdef CMachineProfile _profile_from(profile_json) except *:
    """A profile from the JSON :func:`machine_probe` returned."""
    cdef CMachineProfile profile
    cdef string error
    if not c_profile_from_json(str(profile_json).encode(), profile, error):
        raise ValueError("not a machine profile: "
                         + error.decode(errors="replace"))
    return profile


def machine_refresh(profile_json, *, fs_root="", affinity_override=0):
    """Re-read a profile's live part (CPUs, memory, cgroup).

    Returns
    -------
    tuple of str
        ``(profile_json, log_line)``.
    """
    cdef CMachineProfile profile = _profile_from(profile_json)
    cdef CProbeOptions options
    options.fs_root = str(fs_root).encode()
    options.affinity_override = int(affinity_override)
    with nogil:
        c_refresh_live(profile, options)
    return (c_profile_json(profile).decode(errors="replace"),
            c_machine_log_line(profile).decode(errors="replace"))


def machine_resources(profile_json, *, max_threads=0, max_memory_gb=0.0,
                      gpu="auto", gpu_devices=(), max_gpu_memory_gb=0.0):
    """The resource budget of a profile under a run's switches.

    See ``src/kernel/machine/resources.hpp``: 0 / empty is "not
    given"; a cap above the machine's allowance is lowered to it.

    Returns
    -------
    tuple of str
        ``(budget_json, log_lines)``.
    """
    cdef CMachineProfile profile = _profile_from(profile_json)
    cdef CResourceRequest request
    request.max_threads = int(max_threads or 0)
    request.max_memory_gb = float(max_memory_gb or 0.0)
    request.gpu = str(gpu or "auto").encode()
    request.gpu_devices = _text_list(gpu_devices)
    request.max_gpu_memory_gb = float(max_gpu_memory_gb or 0.0)
    cdef CResourceBudget budget = c_plan_resources(profile, request)
    return (c_budget_json(budget).decode(errors="replace"),
            c_resource_log_lines(profile, budget).decode(errors="replace"))


cdef class MathRouter:
    """The math interface of a run (``src/kernel/machine/math.hpp``).

    Built by :func:`machine_math_router`. Every operation takes and
    returns contiguous numpy arrays and runs on the backend the router
    chooses (falling back to the CPU when a device declines); each
    returns ``(result, backend_id)``.
    """

    def costs(self):
        """The calibrated cost of every (backend, operation) form, as JSON."""
        return c_costs_json(self.router.get().costs()).decode(errors="replace")

    def log_lines(self):
        """The run log's ``[MATH]`` lines: the backends made or not (and
        why), and per operation the backend chosen with every estimate."""
        return c_router_log_lines(deref(self.router.get())).decode(errors="replace")

    def install(self):
        """Make this the router the engine's whole-column kernels route
        through (``machine/column_ops.hpp``) until :meth:`uninstall`, or
        until this object is destroyed."""
        c_set_active_router(self.router.get())

    def uninstall(self):
        """Stop routing the kernels through this router (if it is installed)."""
        if c_active_router() == self.router.get():
            c_set_active_router(NULL)

    def installed(self):
        """Whether the kernels route through this router now."""
        return c_active_router() == self.router.get()

    def __dealloc__(self):
        if self.router.get() != NULL and c_active_router() == self.router.get():
            c_set_active_router(NULL)

    def forms(self, *, lane=True, allow_cpu_lane=False, scale=1.0):
        """The planner's form registry (``machine/forms.hpp``), as JSON.

        Parameters
        ----------
        lane : bool
            Calibrate the distance checks' OpenCL lane against the CPU
            pipeline (it is listed, uncalibrated, otherwise).
        allow_cpu_lane : bool
            Let the lane take an OpenCL device on the host's cores (tests).
        scale : float
            The lane calibration's sizes x this.

        Returns
        -------
        tuple of str
            ``(forms_json, lane_json)``.
        """
        return _router_forms(self.router.get(), self.budget, lane, allow_cpu_lane, scale)

    def sort_keys(self, keys):
        """Sorted int64 keys (a new array)."""
        return _router_sort(self.router.get(), keys)

    def exclusive_scan(self, values):
        """Exclusive running sums (modulo 2**64) of int64 values."""
        return _router_scan(self.router.get(), values)

    def reduce(self, values, kind="sum"):
        """The sum (modulo 2**64), min or max of int64 values."""
        return _router_reduce(self.router.get(), values, kind)

    def segmented_sum(self, row_start, column, x, backend=None):
        """Per-row sums of x over a CSR incidence (row_start, column).

        ``backend`` pins one backend id (no CPU fallback): the answer is
        ``(sums, backend)``, or ``(None, reason)`` when it declines.
        """
        return _router_segmented(self.router.get(), row_start, column, x, backend)

    def connected_components(self, vertices, pairs, backend=None):
        """Each vertex's component, named by its smallest vertex.

        ``backend`` pins one backend id (no CPU fallback): the answer is
        ``(labels, backend)``, or ``(None, reason)`` when it declines.
        """
        return _router_components(self.router.get(), vertices, pairs, backend)

    def window_sum_2d(self, grid, window, step):
        """Sums of an int64 grid over every (window) placed every (step)."""
        return _router_window_sum(self.router.get(), grid, window, step)

    def orientation_signs(self, segments, points):
        """sign((b - a) x (p - a)) per (segment, point), as int8."""
        return _router_signs(self.router.get(), segments, points)

    def arg_sort(self, keys, wide=False):
        """Row indices ordered by the key columns, ties by row (ArgSort).

        ``keys`` is a sequence of 1-D int64 arrays of one length, or one
        2-D C-contiguous int64 array whose COLUMNS are the keys (read in
        place, strided -- no copy). ``wide`` returns int64 indices instead
        of uint32. Returns ``(order, backend_id)``.
        """
        return _router_argsort(self.router.get(), keys, wide)

    def dense_gemm(self, a, b, backend=None):
        """a @ b in float64 when provably exact, else ``(None, "")``.

        ``backend`` pins one backend id (no CPU fallback): the answer is
        ``(product, backend)``, or ``(None, reason)`` when it declines.
        """
        return _router_gemm(self.router.get(), a, b, backend)


def machine_math_router(profile_json, *, max_threads=0, max_memory_gb=0.0,
                        gpu="auto", gpu_devices=(), max_gpu_memory_gb=0.0,
                        calibrate=True, scale=1.0, include_cpu_devices=False,
                        opencl_library="", blas_libraries=None, cache_path="",
                        graphblas_libraries=None, call_grant_gb=0.0):
    """The math router of a run: its backends, calibrated.

    The budget is :func:`machine_resources`' for the same switches; the
    router holds a CPU backend on its threads, an OpenCL backend per
    usable device (none with ``gpu="off"``) and a library backend for
    every optional host library that opens (``blas_libraries``,
    ``graphblas_libraries``; ``[]`` disables one, None keeps the
    defaults), each form measured at two sizes and checked against the
    CPU (``scale`` shrinks the sizes for tests). ``cache_path`` names a
    file of costs to reuse (when it covers every form these backends
    offer) or to write after calibrating. ``call_grant_gb`` is the host
    allowance a call made through this object gets (0: none, so only
    backends that need none -- the CPU -- answer).

    Returns
    -------
    MathRouter
        The router.
    """
    cdef CMachineProfile profile = _profile_from(profile_json)
    cdef CResourceRequest request
    request.max_threads = int(max_threads or 0)
    request.max_memory_gb = float(max_memory_gb or 0.0)
    request.gpu = str(gpu or "auto").encode()
    request.gpu_devices = _text_list(gpu_devices)
    request.max_gpu_memory_gb = float(max_gpu_memory_gb or 0.0)
    cdef CRouterOptions options
    options.calibrate = bool(calibrate)
    options.scale = float(scale)
    options.include_cpu_devices = bool(include_cpu_devices)
    options.opencl_library = str(opencl_library).encode()
    options.cache_path = os.fsencode(cache_path)
    if blas_libraries is not None:
        options.blas_libraries = _text_list(blas_libraries)
    if graphblas_libraries is not None:
        options.graphblas_libraries = _text_list(graphblas_libraries)
    cdef MathRouter router = MathRouter.__new__(MathRouter)
    router.budget = c_plan_resources(profile, request)
    with nogil:
        router.router = c_make_router(profile, router.budget, options)
    cdef int grant_threads = int(json.loads(c_budget_json(router.budget))["threads"])
    router.router.get().set_call_grant(grant_threads, int(float(call_grant_gb or 0.0) * (1 << 30)))
    return router


def machine_npu_runtimes(profile_json, search_path=()):
    """The NPU runtimes of a profiled machine (``machine/npu.hpp``), as JSON.

    Detection only looks for each runtime's library file; no vendor code
    is loaded. ``search_path`` adds folders to search.
    """
    cdef CMachineProfile profile = _profile_from(profile_json)
    cdef vector[string] folders = _text_list(search_path)
    return c_npu_json(c_npu_detect(profile, folders)).decode(errors="replace")


def npu_window_sum_exact(grid, window, step):
    """Whether an NPU window sum over `grid` would be exact.

    Returns
    -------
    tuple of bool
        ``(fp16_output, int8_input_int32_output)``: the two proofs of
        ``machine/npu.hpp`` on this input.
    """
    return _router_npu_window(grid, window, step)


def machine_file_read(path, nbytes=32 << 20):
    """Page-cache residency and a quick sequential-read rate of a file.

    Returns
    -------
    dict
        ``file_bytes``, ``resident_fraction``, ``cached`` (the measured
        range was already in memory, so nothing was read), ``bytes_read``,
        ``mb_per_s``, ``seconds``.

    Raises
    ------
    OSError
        The file cannot be opened or mapped.
    """
    cdef CFileReadRate rate
    cdef string error
    cdef string name = os.fsencode(path)
    cdef int64_t want = int(nbytes)
    cdef cppbool ok
    with nogil:
        ok = c_measure_file_read(name, want, rate, error)
    if not ok:
        raise OSError(error.decode(errors="replace"))
    return {"file_bytes": rate.file_bytes,
            "resident_fraction": rate.resident_fraction,
            "cached": bool(rate.cached), "bytes_read": rate.bytes_read,
            "mb_per_s": rate.mb_per_s, "seconds": rate.seconds}


def strip_merge_fallback_counts():
    """The clusters the strips could not glue, and their rings, in all.

    The safety net answers such a cluster right (it is merged in bands
    instead) but at a cost: on a metal layer of 1.6 M rings the bands took
    over ten times the strips' wall time and twice their added memory. So
    a run reports it: each
    merge that took it logs a warning (``_warn_if_strips_fell_back``)
    and the C++ route's exit summary prints these totals
    (``davinci.cpproute``).

    Returns
    -------
    tuple of int
        ``(clusters, rings)`` since the process began; ``(0, 0)`` on every
        input known so far.
    """
    return c_strip_merge_fallbacks(), c_strip_merge_fallback_rings()


cdef int _warn_if_strips_fell_back(uint64_t clusters_before,
                                   uint64_t rings_before,
                                   size_t stream_rings) except -1:
    """Warn when a span merge just fell back from the strips to the bands.

    Parameters
    ----------
    clusters_before, rings_before : int
        :func:`strip_merge_fallback_counts` read just before the merge.
    stream_rings : int
        The rings of the stream merged, for the message.

    Returns
    -------
    int
        0; a WARNING on the ``davinci`` logger when the counters rose. The
        counters are process-wide, so a merge running beside this one on
        another thread may be counted in this one's warning.
    """
    cdef uint64_t clusters = c_strip_merge_fallbacks() - clusters_before
    if clusters == 0:
        return 0
    cdef uint64_t rings = c_strip_merge_fallback_rings() - rings_before
    _LOG.warning(
        "strip merge: %d cluster(s) of %d rings in all (of a %d-ring stream) "
        "could not be glued along the strips' seams and were merged in bands "
        "instead. The answer stands, but that merge is several times slower "
        "and takes about twice the memory. This is an engine fault: please "
        "report it with the layout.", clusters, rings, stream_rings)
    return 0


def _band_merge_rings(cluster_rings, rings_per_band):
    """Set the sizes of the merge's bands; FOR TESTS ONLY.

    The span merge (``Region.from_spans``) unions a cluster of 131,072 rings
    or more that the strips do not take (the strips' size is lower, so a
    cluster whose sloped edges leave too few seams) in bands of 16,384 rings
    cut in the order of the rings' box centres, the bands in parallel, and
    merges the bands' answers once more. A test lowers both to reach that path with a
    small scene, and restores them.

    Parameters
    ----------
    cluster_rings : int
        The cluster size the bands start from (at least 2).
    rings_per_band : int
        The rings per band (at least 1).

    Returns
    -------
    tuple of int
        ``(cluster_rings, rings_per_band)`` in force before this call.
    """
    for name, value, low in (("cluster", cluster_rings, 2),
                             ("band", rings_per_band, 1)):
        if value < low or value > 0xFFFFFFFF:
            raise ValueError(f"a {name} size is between {low} and 2**32 - 1 "
                             f"rings")
    cdef pair[uint32_t, uint32_t] old = c_set_band_merge_rings(
        cluster_rings, rings_per_band)
    return old.first, old.second


def _band_merge_counts():
    """What the span merge's bands have done; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(merges, cuts_moved)`` since the process began: the clusters merged
        in two bands or more, and the band cuts moved forward so that a
        polygon's hull and its holes (``Region.hull_and_hole_rings``) were
        unioned in one band.
    """
    cdef pair[uint64_t, uint64_t] counts = c_band_merge_counts()
    return counts.first, counts.second


def _merge_passthrough_counts():
    """What the exact merge's pass-through has done; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(merges, rows)`` since the process began: the merges that passed
        lone rectangles through (a positive axis-aligned rectangle whose box
        meets no other row's box, copied into the answer at its own place)
        and how many rows they passed.
    """
    cdef pair[uint64_t, uint64_t] counts = c_merge_passthrough_counts()
    return counts.first, counts.second


def _merge_passthrough(enabled):
    """Let lone rectangles pass through the exact merge (the default) or not; FOR TESTS ONLY.

    Returns
    -------
    bool
        The setting it replaces. Call it while no merge runs.
    """
    return bool(c_set_merge_passthrough(bool(enabled)))


def _large_union_vertex_budget(vertices):
    """Set how many input vertices the merge's large unions hold at once; FOR TESTS ONLY.

    The span merge (``Region.from_spans``) starts a union of a cluster of
    1,024 rings or more, or a banded cluster's last pass, only while the
    input vertices of the large unions running plus its own stay within this
    budget (4,194,304 unless changed), or when none runs. A test lowers it to
    reach the waits with a small scene, and restores it.

    Parameters
    ----------
    vertices : int
        The new budget (at least 1).

    Returns
    -------
    int
        The budget in force before this call.
    """
    if vertices < 1 or vertices > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("a vertex budget is between 1 and 2**64 - 1")
    return c_set_large_union_vertex_budget(vertices)


def _large_union_threads(threads):
    """Set how many of the merge's threads take its large unions; FOR TESTS ONLY.

    The span merge's cluster loop gives the unions of clusters of 1,024
    rings or more, and the banded clusters' last passes, only to its first
    threads (the whole team by default, represented by 2**32 - 1); the
    vertex budget bounds concurrent input. A test can restrict the workers
    and restores the previous limit afterwards.

    Parameters
    ----------
    threads : int
        The new count (at least 1).

    Returns
    -------
    int
        The count in force before this call.
    """
    if threads < 1 or threads > 0xFFFFFFFF:
        raise ValueError("a thread count is between 1 and 2**32 - 1")
    return c_set_large_union_threads(threads)


def _heavy_task_vertex_budget(vertices):
    """Set how many listed vertices the exact booleans' heavy tasks hold at once; FOR TESTS ONLY.

    An exact boolean (``boolean_split``, a merge) runs its tasks in parallel,
    the largest first. A task listing more than budget / (2 x threads)
    vertices is heavy: it starts only while the vertices of the heavy tasks
    running plus its own stay within this budget (16,777,216 unless changed),
    or when none runs. The answer is the same under any budget. A test lowers
    it to reach the waits with a small scene, and restores it.

    Parameters
    ----------
    vertices : int
        The new budget (at least 1).

    Returns
    -------
    int
        The budget in force before this call.
    """
    if vertices < 1 or vertices > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("a vertex budget is between 1 and 2**64 - 1")
    return c_set_heavy_task_vertex_budget(vertices)


def _heavy_task_threads(threads):
    """Set how many of an exact boolean's threads take its heavy tasks; FOR TESTS ONLY.

    The exact boolean's task loop gives its heavy tasks (see
    ``_heavy_task_vertex_budget``) only to its first threads (4 unless
    changed); the others run the light tasks. A test changes it to run the
    heavy tasks on one thread or on all, and restores it.

    Parameters
    ----------
    threads : int
        The new count (at least 1).

    Returns
    -------
    int
        The count in force before this call.
    """
    if threads < 1 or threads > 0xFFFFFFFF:
        raise ValueError("a thread count is between 1 and 2**32 - 1")
    return c_set_heavy_task_threads(threads)


def _stray_hole_counts():
    """What the exact union did with misfiled holes; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(placed, dropped)`` since the process began: the top-level rings
        of negative area in Clipper2's answer tree that were kept as holes
        of the material covering them, and those dropped as loops the
        rounding of a crossing turned inside out.
    """
    cdef pair[uint64_t, uint64_t] counts = c_stray_hole_counts()
    return counts.first, counts.second


def _set_stray_hole_placement(offered):
    """Offer misfiled holes for placement, or drop them all; FOR TESTS ONLY.

    Parameters
    ----------
    offered : bool
        True (the default) keeps a top-level ring of negative area as a
        hole of the material covering it; False drops every such ring, as
        the union's tree reading did before it placed them.

    Returns
    -------
    bool
        The setting replaced. Call it while no merge runs.
    """
    return c_set_stray_hole_placement(bool(offered))


def _set_flat_boolean_answers(enabled):
    """Let a big ``and`` / ``not`` read Clipper2's flat answer; FOR TESTS ONLY.

    Parameters
    ----------
    enabled : bool
        True (the default) reads a big task's hole-free answer as flat
        paths, each its own polygon; False always reads Clipper2's tree,
        as before -- the rows are the same either way, which is what a
        test compares.

    Returns
    -------
    bool
        The setting replaced. Call it while no boolean runs.
    """
    return c_set_flat_boolean_answers(bool(enabled))


def _flat_boolean_answer_counts():
    """How big ``and`` / ``not`` tasks were read; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(flat, again_as_tree)`` since the process began: the tasks whose
        hole-free answer was read as flat paths, and those whose answer had
        a hole and was computed again as a tree.
    """
    cdef pair[uint64_t, uint64_t] counts = c_flat_boolean_answer_counts()
    return counts.first, counts.second


def _boolean_task_counts():
    """The exact booleans' work; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(tasks, vertices)`` since the process began: the tasks that
        reached a polygon-clipping pass other than a plain merge's, and the
        vertices their passes were given.
    """
    cdef pair[uint64_t, uint64_t] counts = c_boolean_task_counts()
    return counts.first, counts.second


def _net_prepare_team_regions():
    """Passes of the net join's layer preparation long enough for a team; FOR TESTS ONLY.

    Returns
    -------
    int
        Since the process began, counted by the grain alone (one thread per
        65,536 rings, so from 131,072), whatever threads the process has: a
        small layer's preparation counts none.
    """
    return c_prepare_team_regions()


def _cluster_team_counts():
    """Ring clustering on a thread team; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(calls, regions)`` since the process began: the clusterings of
        more than 2,048 boxes, and the thread-team regions they opened
        (one each).
    """
    cdef pair[uint64_t, uint64_t] counts = c_cluster_team_counts()
    return counts.first, counts.second


def _cluster_cell_pair_tests():
    """The box pairs the ring clustering tested inside its grid's cells since the process began; FOR TESTS ONLY.

    Returns
    -------
    int
        One per pair of boxes stamped into one cell.
    """
    return c_cluster_cell_pair_tests_count()


def source_coverage(x, y, sizes, *, bint _native=False):
    """Prepare per-source nonzero coverage entirely in the native kernel.

    Returns
    -------
    tuple or None
        Replacement x, y, sizes, source indices, or None for ordinary rings.
        Keyhole holes stay within their source row. Each source counts once.
    """
    cdef _PredicateRings rings = _predicate_rings(x, y, sizes)
    cdef vector[int64_t] ox, oy, ns, source
    cdef cppbool changed
    with nogil:
        changed = c_source_coverage(rings.x.data(), rings.y.data(), rings.counts.data(),
                                    rings.counts.size(), ox, oy, ns, source)
    if not changed:
        return None
    return (_audit_words(ox, _native), _audit_words(oy, _native),
            _audit_words(ns, _native), _audit_words(source, _native))


def _ring_crosses_itself(x, y):
    """Whether one closed ring crosses itself; FOR TESTS ONLY.

    The span merge's own test (``bridge::exact_ring_crosses_itself``): true
    when the ring's winding number can leave {0, s} for one sign s -- two
    of its edges cross, or two passes through one point or the two ends of
    a stretch it runs back over leave on opposite sides (or the test does
    not decide: three passes through one point, an overlap running the
    same way). A ring that only touches itself (a keyhole's cut line, a
    spike, a vertex resting on its own edge) is false, and a false ring
    winds 0 or s around every point off it.

    Parameters
    ----------
    x, y : array_like
        The ring's vertices, integers within +-2**60; the ring closes by
        itself (a repeated closing point is allowed).

    Returns
    -------
    bool
    """
    cdef _PredicateArgument xs = _predicate_argument("x", x)
    cdef _PredicateArgument ys = _predicate_argument("y", y)
    xs.freeze(True)
    ys.freeze(True)
    cdef cppbool crosses
    with nogil:
        crosses = predicate_crosses(xs.words, ys.words)
    return bool(crosses)


def _join_at_points(x, y, sizes, stitch=True, *, bint _native=False):
    """Merged rings joined where they touch, as every merge joins its union's answer; FOR TESTS ONLY.

    The merges' own last step (``bridge::exact_join_at_points``): with
    ``stitch``, rings touching at a point stitched first (as for an answer
    of several outers); then each edge split where a vertex lies strictly
    inside it, and the boundary walked so that material touching at a point
    is one polygon and an empty region it encloses a hole (an answer of one
    outer takes only these). A merge reaches it only with what its union
    answered; this hands it rings the union rarely draws (two rings
    overlapping along a line), so a test can hold each case to its answer.

    Parameters
    ----------
    x, y, sizes : array_like
        A checked ring stream (``_stream``): ring r is the next
        ``sizes[r]`` points, wound with the material on its left -- an
        outer counter-clockwise, a hole clockwise.
    stitch : bool
        Stitch rings touching at a point before the split.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)`` int64: the joined rings, wound the same way.
    """
    cdef _PredicateRings rings = _predicate_rings(x, y, sizes, False, type(stitch) is bool)
    cdef cppbool join = bool(stitch)
    cdef vector[int64_t] ox, oy, ns
    with nogil:
        c_join_at_points(rings.x.data(), rings.y.data(), rings.counts.data(), rings.counts.size(),
                         join, ox, oy, ns)
    return _audit_words(ox, _native), _audit_words(oy, _native), _audit_words(ns, _native)


def ring_pairs_sharing_area(ax, ay, a_sizes, bx, by, b_sizes, pair_a, pair_b, *, bint _native=False):
    """Per pair of rings, whether they share area under the reference's grid rule.

    ``bridge::ring_pairs_sharing_area``: the area test of
    :meth:`Region.rows_sharing_area` -- the reference tool's rule, where
    crossings off the grid are rounded onto it and the edges near them
    bent -- for one receiver ring against one partner ring at a time.

    Parameters
    ----------
    ax, ay, a_sizes : array_like
        The receivers' ring stream: vertices, and vertices per ring.
    bx, by, b_sizes : array_like
        The partners' ring stream.
    pair_a, pair_b : array_like
        Ring positions, one pair per entry, int64.

    Returns
    -------
    numpy.ndarray
        uint8 per pair: 1 the two share area, 0 they do not, 2 undecided
        (the receiver is not rectilinear or has more than 256 edges, or a
        ring is degenerate): the caller's own answer stands.

    Raises
    ------
    ValueError
        For columns of unequal lengths, sizes that do not tile them, or a
        negative size.
    IndexError
        For a pair naming no ring.
    """
    return _predicate_pairs(ax, ay, a_sizes, bx, by, b_sizes, pair_a, pair_b, _native)


include "_port_component_columns.pxi"


#: Rings with more vertices than this get an edge index when the extraction
#: prepares their layer (``connectivity/net_components.hpp``); a layer
#: summary's ``banded_edges`` counts the vertices of the rings past it.
NET_INDEXED_RING_VERTICES = int(c_net_indexed_ring_vertices)


def net_components(streams, pairs, int threads=0, int64_t lane_min_rings=0,
                   int64_t lane_budget=0, int64_t lane_min_join_rings=16384, *, bint _native=False,
                   summaries=None):
    """Label every ring of a layer stack with its net, in C++.

    Parameters
    ----------
    streams : sequence of tuple
        One ``(x, y, sizes)`` ring stream per layer, in registration
        order: x and y int32 or int64 (one width per layer, read in
        place), sizes the int64 vertex count per ring. Ring ``i`` of layer
        ``k`` is global ring ``sum(rings of layers < k) + i``. With
        ``summaries`` an entry may instead be a CALLABLE answering that
        stream: it is called just before the layer's first join and what
        it answered is dropped after the layer's last, so a chain stack
        holds two or three layers' streams at a time instead of every
        layer's (the deep extraction's expanded copies).
    pairs : iterable of tuple
        The conducting layer pairs: ``(k, k)`` for a layer's own touches,
        ``(a, b)`` for a declared connection.
    threads : int, optional
        The OpenMP team; 0 is the runtime's current setting.
    lane_min_rings : int, optional
        With a configured device lane (:func:`lane_configure`), a stack of
        at least this many rings runs its joins on the device (the labels
        are the same); 0, the default, keeps every join on the host.
    lane_budget : int, optional
        Host bytes the device's transfers may pin (at least 32 MiB).
    lane_min_join_rings : int, optional
        On the device, a join of fewer rings (both sides) still runs on the
        host, where it is faster; 0 sends every join to the device (tests).
    summaries : sequence of tuple, optional
        One ``(rings, vertices, banded_edges)`` per layer, known before
        its stream is read: the ring count (its rings' positions in the
        labels; a stream of other than that many rings is refused with
        ValueError), the vertex count and the vertices of the rings past
        :data:`NET_INDEXED_RING_VERTICES` (the device admission's
        estimate). Given, the streams are read on demand as described
        above; the labels are those of the eager form.

    Returns
    -------
    numpy.ndarray
        int64 per global ring: its net, dense from 0, numbered in the
        order of each net's smallest global ring. Equal values are one
        net.
    dict
        What the extraction did: ``nets`` (the net count),
        ``box_candidates``, ``exact_tests``, ``touching_pairs``,
        ``indexed_rings``, ``index_entries``, ``peak_prepared_bytes``,
        ``device_joins`` (joins the device answered; the candidate and test
        counts then cover the host's part only), and where the time went:
        ``device_stack_seconds`` (preparing and uploading the stack),
        ``device_join_seconds`` (the device's joins) and
        ``host_join_seconds`` (the rest of the joins); of the host's part,
        ``prepare_seconds`` (the layers' boxes, trees and edge indexes),
        ``join_seconds`` (the parallel searches and the unions they make) and
        ``unite_seconds`` (flattening the forest after each host join).

    Raises
    ------
    TypeError
        For columns that are not integers, or x and y of two widths.
    ValueError
        For columns of two lengths, a negative size, or sizes that do
        not add up to the vertex count.
    OverflowError
        For 2**32 rings or more over the stack, a coordinate beyond
        +-2**60 (the geometry core's range), or an edge-indexed ring of
        more than 2**32 / 8 vertices.
    IndexError
        For a pair that names a layer past the stack.

    Notes
    -----
    Two rings conduct when they share a point (a crossing, a touch, a
    shared corner, one inside the other) and are on one layer or on a
    declared pair; a net is a connected component of that relation
    (``src/kernel/connectivity/net_components.hpp``). Each layer is
    prepared once (a box tree, an edge index per large ring; about 54
    bytes per ring) just before its first join and released after its
    last, and each pair is one parallel join; the cross joins run in
    stack order, so a chain stack holds two layers prepared at a time.
    Native int32 coordinates are read in place. The validated sizes and
    wide coordinates belong to the call across later layer conversions.
    """
    cdef CNetLaneOptions lane
    lane.min_rings = max(lane_min_rings, 0)
    lane.budget_bytes = max(lane_budget, 0)
    lane.min_join_rings = max(lane_min_join_rings, 0)
    if summaries is not None:
        return _net_command_source(streams, summaries, pairs, threads, lane, _native)
    return _net_command(streams, pairs, threads, lane, _native)


#: Why :func:`component_totals` declined, by the C++ side's code.
_TOTALS_REFUSALS = {1: "sloped edge", 2: "negative winding", 3: "sweeps disagree",
                    4: "ring crosses itself"}


def component_totals(x, y, sizes, comp, int n_comp, bint perimeter, int threads=0,
                     uint64_t band_vertices=0, uint64_t batch_vertices=0, take=None, *, bint _native=False):
    """Per-component union area and boundary length of Manhattan rings, in C++.

    Parameters
    ----------
    x, y, sizes : array
        The rings' stream (any winding; each ring is made positive, as the
        merge makes it). Read as int64.
    comp : array
        int64 component per ring, each in ``[0, n_comp)``.
    n_comp : int
        Component count (the length of the answer).
    perimeter : bool
        Whether the boundary length is wanted (else it comes back zero and
        only the area sweep runs).
    threads : int, optional
        The OpenMP team; 0 is the runtime's current setting.
    band_vertices : int, optional
        A component of more vertices is swept in bands across its sweep
        (up to one per thread); 0 is the default, 2**18. A test lowers it.
    batch_vertices : int, optional
        The components are swept in batches of whole components, in
        component order, each of at most this many vertices (a larger
        component alone), one batch's tasks held at a time; 0 is one batch.
        The answer does not depend on it.
    take : array, optional
        One flag a ring (uint8): only the flagged rings are swept, the others
        are not there -- 1.2.0's split sweeps its Manhattan copies and its
        near copies over the same stream. None takes every ring.

    Returns
    -------
    tuple or str
        ``(area, boundary)``, int64 per component: the area in square dbu
        and the boundary length in dbu of the union of each component's
        rings -- what merging each component and measuring its polygons
        answers -- or, when the C++ side declines, the reason (a ring with
        a sloped edge, a ring crossing itself, or a point winding below
        zero); the caller then merges instead.

    Notes
    -----
    Two sweeps per component (``src/kernel/connectivity/
    component_totals.hpp``), the components in parallel; no polygon is
    built. Memory while a component is swept: 24 B per edge, 8 B per
    distinct coordinate and 42 B per elementary interval of its rings.
    INT32 COORDINATES ARE READ IN PLACE: widened to int64 here they were a
    whole layer's copy at 16 B a vertex (0.9 GB for GF180 caravel's 13.7 M
    contacts), whatever the batches. So are plain int64 words when every
    argument is a NumPy array (exactly ndarray, ``take`` an array or None):
    the sizes, wide coordinates and labels are read where they lie, as the
    net extraction reads a plain stack; any other argument keeps the copies
    the call owns, because converting it could change a column already
    checked.
    """
    return _component_command(x, y, sizes, comp, n_comp, perimeter, take, threads,
                              band_vertices, batch_vertices, NetMeasureMethod.Sweep, _native)


def component_ring_split(x, y, sizes, comp, take=None, int threads=0, *, bint _native=False):
    """1.2.0's split of a layer's copies for the totals, in C++.

    Parameters
    ----------
    x, y, sizes : array
        The rings' stream (int32 columns are read in place).
    comp : array
        int64 component per ring.
    take : array, optional
        uint8 per ring: only these rings are classed (the others answer 0).

    Returns
    -------
    tuple of numpy.ndarray
        ``(sloped, near)``, uint8 per ring: a sloped edge (the closing one
        included); not sloped and its box grown by one dbu meeting a sloped
        ring's box of the same component (``connectivity/
        component_totals.hpp``, ``component_ring_split``).
    """
    return _component_command(x, y, sizes, comp, 0, False, take, threads,
                              0, 0, NetMeasureMethod.Split, _native)


def component_merged_totals(x, y, sizes, comp, int n_comp, bint perimeter, take=None,
                            uint64_t batch_vertices=0, int threads=0, *, bint _native=False):
    """Per-component merged area and boundary length of the flagged rings, in C++.

    Parameters
    ----------
    x, y, sizes : array
        The rings' stream (int32 columns are read in place).
    comp : array
        int64 component per ring, each in ``[0, n_comp)``.
    n_comp : int
        Component count (the length of the answer).
    perimeter : bool
        Whether the boundary length is wanted (else zeros).
    take : array, optional
        uint8 per ring: only these rings are merged (1.2.0's split hands
        ``B u S``); None takes every ring.
    batch_vertices : int, optional
        Batches of whole components of at most this many vertices, one
        batch at a time (1.2.0's ``_merged_component_batches``); 0 is one.

    Returns
    -------
    tuple of numpy.ndarray
        int64 area (dbu^2) and boundary length (dbu) per component: each
        component's merge measured as ``port_p5_net_geometry`` measures a
        net (``connectivity/component_totals.hpp``, ``merged_totals``).
    """
    return _component_command(x, y, sizes, comp, n_comp, perimeter, take, threads,
                              0, batch_vertices, NetMeasureMethod.Merge, _native)


def merged_totals_batches(reset=False):
    """The split's merged share's batches; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(batches, most vertices in one batch)`` since the last reset.
    """
    cdef pair[uint64_t, uint64_t] counts = c_merged_totals_batches(bool(reset))
    return counts.first, counts.second


def merged_totals_strips(reset=False):
    """The merged share's strip-wise components; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(components totalled by strips, strips merged, most vertices one
        strip held)`` since the last reset: a Manhattan component above the
        batch is totalled strip by strip (``component_merged_totals``).
    """
    cdef uint64_t out[3]
    c_merged_totals_strips(bool(reset), out)
    return out[0], out[1], out[2]


def component_totals_batches(reset=False):
    """The component sweep's batches; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(batches, most vertices in one batch)`` since the last reset;
        ``reset`` zeroes both after reading them.
    """
    cdef pair[uint64_t, uint64_t] counts = c_component_totals_batches(bool(reset))
    return counts.first, counts.second


def _integers(name, column, ndim):
    """One column as an integer array of ``ndim`` dimensions, or refuse.

    Raises
    ------
    TypeError
        For a column that is not integers (an empty one may be any type).
    ValueError
        For a column of another dimension.
    """
    arr = np.asarray(column)
    if arr.ndim != ndim:
        raise ValueError(f"ring stream: {name} must be {ndim}-D, "
                         f"not {arr.ndim}-D")
    if arr.size and arr.dtype.kind not in "iu":
        raise TypeError(f"ring stream: {name} must hold integers, "
                        f"not {arr.dtype}")
    return arr


#: The largest |coordinate| the geometry core's geometry takes (``_stream``).
_COORDINATE_LIMIT = 1 << 60


cdef object _u32_ids(object raw, str message):
    if raw.size:
        if raw.dtype.kind == "O":
            import operator
            raw = np.frompyfunc(operator.index, 1, 1)(raw)
        elif raw.dtype.kind not in "iu":
            raise ValueError(message)
        if not (raw.dtype.kind == "u" and raw.itemsize <= 4):
            if int(raw.min()) < 0 or int(raw.max()) > 4294967295:
                raise ValueError(message)
    return np.asarray(raw, dtype=np.uint32)


cdef object _tile_sizes(object value):
    a = np.ascontiguousarray(value)
    if a.size and a.dtype.kind not in "iu":
        if a.dtype.kind != "O":
            raise TypeError("ring sizes must hold integers")
        import operator
        a = np.frompyfunc(operator.index, 1, 1)(a)
    return _private_column(np.ascontiguousarray(a, dtype=np.int64))


cdef object _coordinate_words(object value):
    """Check the input width before any conversion can discard coordinate bits."""
    a = np.asarray(value)
    if a.size:
        if a.dtype.kind == "O":
            import operator
            a = np.asarray(np.frompyfunc(operator.index, 1, 1)(a), dtype=np.int64)
        elif a.dtype.kind not in "iu":
            raise TypeError("coordinates must hold integers")
        elif a.dtype.kind == "u" and a.itemsize == 8 and int(a.max()) > INT64_MAX:
            raise OverflowError("coordinate exceeds int64")
    return a


def _stream(x, y, sizes, keep_width=False):
    """Three contiguous int64 columns of a CHECKED ring stream.

    With ``keep_width``, int32 coordinates come back as contiguous int32
    columns, not widened (a caller whose C++ side reads them in place);
    any other width is int64 as without it.

    Raises
    ------
    TypeError
        For a column that is not integers, or x and y of two widths.
    ValueError
        For a column that is not one-dimensional, x and y of two
        lengths, a coordinate beyond +-2**60, a negative size, or sizes
        that do not add up to the vertex count.

    Notes
    -----
    THE C++ SIDE TRUSTS THE STREAM: it walks ``sizes`` and reads that
    many vertices from ``x`` and ``y``. A stream whose sizes overrun the
    columns was read out of bounds -- a segmentation fault for
    ``sizes = [4, 50000000]`` over four vertices, a garbage coordinate for
    a ``y`` one short. Every stream is checked here, before that walk.

    THE COORDINATES ARE BOUNDED TOO, at +-2**60 (the C++ side holds the
    same bound): the geometry core's geometry takes spans, cell offsets and
    cross products in int64, which a coordinate past that range
    overflows. An int32 layout is 2**29 times inside it.
    """
    return _export_checked_stream(x, y, sizes, keep_width)


cdef object _private_column(object column):
    """Retain the admission of read-only contiguous buffers when taking a snapshot."""
    out = column.copy(order="C")
    if column.flags.c_contiguous and not column.flags.writeable:
        out.setflags(write=False)
    return out


cdef object _aligned_column(object values):
    column = np.asarray(values)
    return column if column.flags.aligned else _private_column(column)


cdef tuple _checked_ring_columns(x, y, sizes, bint keep_width=False, bint own=True):
    xs = _integers("x", x, 1)
    ys = _integers("y", y, 1)
    ss = _integers("sizes", sizes, 1)
    if xs.size and ys.size and xs.dtype != ys.dtype:
        raise TypeError(f"ring stream: x and y share one width, "
                        f"not {xs.dtype} and {ys.dtype}")
    if xs.shape[0] != ys.shape[0]:
        raise ValueError(f"ring stream: x and y have {xs.shape[0]} and "
                         f"{ys.shape[0]} vertices")
    if own and xs.dtype.itemsize == 8:
        xs = _private_column(xs)
        ys = _private_column(ys)
    cdef Result bounds = _stream_range(xs, ys)
    if bounds.failure == Failure.coordinate:
        name = "x" if bounds.field == Field.x else "y"
        raise ValueError(f"ring stream: a {name} coordinate beyond "
                         f"+-2**60, the geometry core's range")
    ss = np.ascontiguousarray(ss, dtype=np.int64)
    if own:
        ss = _private_column(ss)
    _stream_exact_sizes(ss, xs.shape[0])
    width = np.int32 if keep_width and xs.dtype == np.int32 and ys.dtype == np.int32 else np.int64
    if not own:
        return np.ascontiguousarray(xs, dtype=width), np.ascontiguousarray(ys, dtype=width), ss
    return (np.require(xs, dtype=width, requirements=["C", "A"]),
            np.require(ys, dtype=width, requirements=["C", "A"]),
            np.require(ss, requirements=["A"]))


def check_stream(x, y, sizes):
    """A ring stream as three contiguous int64 columns, once checked.

    Parameters
    ----------
    x, y, sizes : array
        The ragged stream.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)``, int64.

    Raises
    ------
    TypeError, ValueError
        For a stream the C++ side could not walk safely (see ``_stream``).
    """
    return _stream(x, y, sizes)


def unique_box_rows(rows):
    """The distinct rows of an ``(n, 4)`` int64 table, sorted, in C++.

    Parameters
    ----------
    rows : numpy.ndarray
        ``(n, 4)`` integer rows (read as int64; copied once when not
        C-contiguous int64).

    Returns
    -------
    numpy.ndarray
        ``(k, 4)`` int64: each distinct row once, in ascending lexicographic
        order of the signed columns -- ``numpy.unique(rows, axis=0)``,
        value for value.

    Raises
    ------
    ValueError
        If ``rows`` is not two-dimensional with four columns.

    Notes
    -----
    numpy sorts such a table as a structured type, one generic comparison
    call per compare; this sorts 32-byte keys (``bridge/row_unique.hpp``).
    Cost: O(n log n), the interpreter lock released; memory, one copy of
    the rows while sorting plus the answer.
    """
    table = np.ascontiguousarray(rows, dtype=np.int64)
    if table.ndim != 2 or table.shape[1] != 4:
        raise ValueError(f"unique_box_rows: rows of shape {table.shape}, not (n, 4)")
    cdef size_t n = table.shape[0]
    out = np.empty((n, 4), dtype=np.int64)
    if n == 0:
        return out
    cdef int64_t[:, ::1] src = table
    cdef int64_t[:, ::1] dst = out
    cdef size_t kept
    with nogil:
        kept = c_unique_sorted_rows4(&src[0, 0], n, &dst[0, 0])
    if kept < n:
        dst = None
        out.resize((kept, 4), refcheck=False)
    return out


cdef void _fill64(vector[int64_t]& out, values) except *:
    """``out`` = the values of a one-dimensional int64 array-like, copied once."""
    cdef int64_t[::1] checked
    cdef _StreamInput source
    if isinstance(values, _PinnedColumn):
        source = _stream_input("values", values)
    elif type(values) is np.ndarray and values.ndim == 1 and values.dtype.kind in "iu":
        source = _stream_input("values", values)
    else:
        raw = np.ascontiguousarray(values, dtype=np.int64)
        checked = raw
        source = _stream_input("values", raw)
    if source.readonly_i64():
        raise ValueError("buffer source array is read-only")
    with nogil:
        stream_fill64(out, source.column)


cdef object _take64(vector[int64_t]& v):
    """Copy an int64 vector to the caller and release its storage."""
    arr = _copy64(v)
    stream_release64(v)
    return arr


cdef object _take_coords(vector[int64_t]& v, bint narrow):
    """Export coordinates at the requested width, or return None on int32 overflow."""
    cdef size_t n = v.size()
    cdef int32_t[::1] target
    cdef cppbool fits
    if not narrow:
        return _take64(v)
    try:
        with nogil:
            fits = fits_i32(v.data(), n)
        if not fits:
            return None
        arr = np.empty(n, dtype=np.int32)
        target = arr
        if n:
            with nogil:
                copy_i32(v.data(), n, &target[0])
        return arr
    finally:
        stream_release64(v)


cdef object _copy64(vector[int64_t]& v):
    """Export one copy of a native int64 column."""
    arr = np.empty(v.size(), dtype=np.int64)
    cdef int64_t[::1] target = arr
    if v.size():
        with nogil:
            stream_copy64(v, &target[0])
    return arr


def pair_polygons(first, second, int64_t e):
    """Every edge pair's polygon, enlarged by ``e``; the degenerate ones dropped.

    Parameters
    ----------
    first, second : tuple of array
        The pairs' two edges, four integer columns each: ``(x1, y1, x2, y2)``.
    e : int
        The enlargement in dbu, of either sign.

    Returns
    -------
    tuple or None
        ``(x, y, sizes, keep)``: int64 vertex stream of the surviving rings
        (first vertex not repeated), int64 vertices per ring (three or
        four), and one bool per pair. None when ``|e|`` is past ``2**30``, a
        coordinate leaves ``+-2**29`` or a hull walk does not settle; the
        caller then refuses the call (the command's interface, or an
        OverflowError).

    Notes
    -----
    ``bridge::pair_polygons``: per pair, the same integers release
    1.2.0's Python kernel (``compute.pairconv.pair_polygons``) formed.
    Memory: the eight columns widened to int64 when they are not, and the
    answer.
    """
    first, second = tuple(first), tuple(second)
    if len(first) + len(second) < 8:
        raise ValueError("pair_polygons: eight one-dimensional columns of one length")
    cols = [_pair_column(c) for c in (*first, *second)]  # loop-ok: eight columns
    cdef _PairColumn col = cols[0]
    cdef size_t count = col.borrowed.shape[0] if col.borrowed is not None else col.rows
    for col in cols:  # loop-ok: argument columns
        if col.borrowed is not None:
            col.ndim = col.borrowed.ndim
            if col.ndim == 1:
                col.rows = col.borrowed.shape[0]
        if col.ndim != 1 or <size_t>col.rows != count:
            raise ValueError("pair_polygons: eight one-dimensional columns of one length")
    cdef const int64_t* ptrs[8]
    cdef int64_t[::1] checked
    cdef int k
    for k in range(8):  # loop-ok: eight columns
        col = cols[k]
        if col.borrowed is not None:
            checked = col.borrowed
            col.source = _stream_input("coordinate", col.borrowed)
            col.words.assign(col.source.column, 8)
        elif col.source.readonly_i64():
            raise ValueError("buffer source array is read-only")
        ptrs[k] = <const int64_t*>col.words.data()
    cdef vector[int64_t] x
    cdef vector[int64_t] y
    cdef vector[int64_t] sizes
    cdef vector[uint8_t] keep
    cdef cppbool ok
    with nogil:
        ok = c_pair_polygons(ptrs, count, e, x, y, sizes, keep)
    if not ok:
        return None
    return _take64(x), _take64(y), _take64(sizes), _geom_bytes(keep).view(bool)


cdef object _owned_columns(void* block, int64_t rows, bint wide):
    """Eight C++ columns as one ``(8, rows)`` numpy array that OWNS them.

    Parameters
    ----------
    block : void*
        ``rows * 8`` int32 (or int64 with ``wide``) values from malloc,
        column-major; null when ``rows`` is 0.
    rows : int
        Values per column.
    wide : bool
        int64 columns, else int32.

    Returns
    -------
    numpy.ndarray
        The block itself, no copy: a Cython array frees it with ``free``
        when the last view of it goes, and every column the product makes
        of it (``out[c]``) is such a view.
    """
    cdef view.array owner
    if rows == 0 or block == NULL:
        free(block)
        return np.zeros((8, 0), dtype=np.int64 if wide else np.int32)
    try:
        if wide:
            owner = <int64_t[:8 * rows]> <int64_t*> block
        else:
            owner = <int32_t[:8 * rows]> <int32_t*> block
    except:
        free(block)
        raise
    owner.callback_free_data = free
    return np.asarray(owner).reshape(8, rows)


def sized_per_frame(uint32_t layer_key, x, y, sizes, frame, int64_t dx,
                    int64_t dy, int32_t mode, *, bint owned=False):
    """A ring stream sized frame by frame: the deep route's ``sized``.

    Parameters
    ----------
    layer_key : int
        ``layer << 16 | datatype``.
    x, y : numpy.ndarray
        The vertices, int32 or int64 (one width for both): read in place.
    sizes : numpy.ndarray
        int64 vertices per ring, in the product's convention; they must
        add up to ``len(x)`` (checked in C++ before any ring is read).
    frame : numpy.ndarray
        int64 per ring: the cell whose coordinates the ring is in.
    dx, dy : int
        The offsets in whole dbu, as :meth:`Region.sized` takes them.
    mode : int
        The corner mode code, as :meth:`Region.sized` takes it.

    Returns
    -------
    tuple
        ``((x, y, sizes), out_frame, 0)``: the answer as a product ring
        stream (int64; one clockwise ring per polygon, its holes keyholed
        in) and the int64 frame of each ring, frames ascending -- or
        ``(None, None, refusal)`` with :meth:`Region.sized`'s refusal codes,
        for the caller to fall back on.

    Raises
    ------
    TypeError
        For columns that are not int32 / int64, or of two widths.
    ValueError
        For columns of two lengths, a frame column that is not one per
        ring, sizes that do not tile the columns, or an unknown mode.

    Notes
    -----
    EACH FRAME IS MERGED AND SIZED ON ITS OWN (``bridge::
    sized_rings_per_frame``), so whatever must meet in one answer has to
    be in one frame already: the caller lifts rings that meet, or whose
    boxes a growth would bring together, into a common frame first (the
    halo grouping). Rows of different frames are not fused with each
    other: a miter reaching beyond the offset may make two overlap.

    Internal consumers can retain the answer as native columns, with
    coordinates at the input run width. Public exports use int64.
    """
    return _p2_frame_command(layer_key, x, y, sizes, frame, dx, dy, mode, owned)


cdef object _gather_frames(vector[CRingStream]& answers, vector[int64_t]& frames,
                           bint owned=False, bint narrow=False):
    """Gather each frame directly into its final coordinate and attribution columns."""
    cdef P2FrameStream out
    with nogil:
        out = p2_gather_frames(answers, frames, narrow)
    x, y = numpy_column_v1(None, out.x), numpy_column_v1(None, out.y)
    sizes, owners = numpy_column_v1(None, out.sizes), numpy_column_v1(None, out.frames)
    if owned:
        return (x, y, sizes), owners, 0
    return (x.export(), y.export(), sizes.export()), owners.export(), 0


#: The kernels' codes per product word (src/kernel/checks/pair_rules.hpp and
#: distance_checks.hpp).
_FACING = {"material": 0, "empty": 1}
_POOLS = {"two_layer": 0, "self": 1, "intra": 2}
_METRICS = {"euclidian": 0, "square": 1, "projection": 2}
_ZERO_DISTANCE = {"never": 0, "overlapping": 1, "collinear_touching": 2,
                  "touching": 3, "always": 4}
#: The net constraint of a distance check, as ``checks::NetMatch`` codes.
_NET_MATCH = {"any": 0, "same": 1, "different": 2}

#: ``Region.clip_edges``' piece choices, as ``bridge::EdgeClipKeep`` codes.
_CLIP_KEEP = {"inside_part": 0, "outside_part": 1, "and": 2, "not": 3}

#: ``Edges.boolean``'s operators, as ``bridge::EdgeBooleanKeep`` codes.
_EDGE_BOOLEAN_KEEP = {"and": 0, "not": 1}

#: ``Region.extent_rows``' measures, as ``bridge::BoxExtent`` codes.
_BOX_EXTENT = {"width": 0, "height": 1, "min": 2, "max": 3}


include "_port_edge_rows.pxi"


cdef class Edges:
    """One flat-engine ``EdgeSet``.

    Notes
    -----
    Built only by a :class:`Region` operation or :meth:`from_rows`.
    """


    @staticmethod
    cdef Edges wrap(unique_ptr[CEdgeSet] ptr, uint32_t layer_key):
        cdef Edges out = Edges.__new__(Edges)
        out._impl = move(ptr)
        out.layer_key = layer_key
        return out

    @staticmethod
    def from_rows(uint32_t layer_key, rows):
        """An edge set over product edge rows.

        Parameters
        ----------
        layer_key : int
            ``layer << 16 | datatype``.
        rows : array
            ``(n, 4)`` x1, y1, x2, y2 in the product's (clockwise)
            direction.

        Returns
        -------
        Edges
            The set, every edge reversed to the geometry core's direction.

        Raises
        ------
        TypeError, ValueError
            For rows that are not ``(n, 4)`` integers.
        OverflowError
            For a coordinate past int32.
        """
        if isinstance(rows, _P2EdgeTable):
            return (<_P2EdgeTable>rows).edges(layer_key)
        return _edges_from_table(layer_key, rows)

    def count(self):
        """How many edges.

        Returns
        -------
        int
            The edge count.
        """
        return self._impl.get().size()

    def rows(self, *, bint _native=False):
        """The edges, in the product's direction.

        Returns
        -------
        numpy.ndarray
            ``(n, 4)`` int32 x1, y1, x2, y2.
        """
        cdef vector[int32_t] out
        edges_from_edge_set(self._impl.get()[0], True, out)
        if _native:
            return pinned_column_v1(None, take_result(out))
        return _hier_export32(out).reshape(-1, 4)

    def with_angle(self, double lo, double hi, bint absolute, bint exact,
                   bint negate):
        """Edges by orientation.

        Parameters
        ----------
        lo, hi : float
            Degrees: the window ``[lo, hi)``, or with ``exact`` the one
            angle ``lo``.
        absolute : bool
            Compare the angle's magnitude.
        exact : bool
            The exact form.
        negate : bool
            Keep the edges the selector rejects.

        Returns
        -------
        Edges
            The selection.
        """
        cdef CEdgeSet* me = self._impl.get()
        if exact:
            if negate:
                return Edges.wrap(me.without_angle_value(lo, absolute),
                                  self.layer_key)
            return Edges.wrap(me.with_angle_value(lo, absolute),
                              self.layer_key)
        if negate:
            return Edges.wrap(me.without_angle_range(lo, hi, absolute),
                              self.layer_key)
        return Edges.wrap(me.with_angle_range(lo, hi, absolute),
                          self.layer_key)

    def rows_of(self, Edges subset, *, bint _native=False):
        """Where the edges of a selection of this set sit in it.

        Parameters
        ----------
        subset : Edges
            An in-order selection of this set's edges.

        Returns
        -------
        numpy.ndarray
            int64, one position per edge of ``subset``, in its order; -1
            from the first edge not found walking forward.
        """
        cdef vector[int64_t] rows = subset_edge_rows(self._impl.get()[0],
                                                     subset._impl.get()[0])
        return _audit_words(rows, _native)

    def length_rows(self, lo, hi, bint hi_inclusive, bint negate,
                    bint points_live=False, *, bint _native=False):
        """The positions of the edges a length window keeps (or rejects).

        Parameters
        ----------
        lo, hi : int or None
            The window's bounds in dbu, each at least 0 and inside int64;
            None drops the term.
        hi_inclusive : bool
            The exact form: ``length <= hi`` instead of ``length < hi``.
        negate : bool
            ``without_length``: the edges outside the window.
        points_live : bool, optional
            Measure a zero-length edge at length 0 instead of dropping it:
            the reading of a MERGED set, whose points are lone points no
            merged edge holds.

        Returns
        -------
        numpy.ndarray or None
            int64 positions in this set, ascending; None when a
            coordinate of the set lies outside the product's +-2**29
            window, so the caller answers otherwise
            (``bridge/edge_length.hpp``).

        Notes
        -----
        The edges' rounded lengths, a zero-length edge kept by neither
        form unless ``points_live``. The edge cache is read in 1 MiB blocks: 8 B per kept edge,
        nothing per edge read.
        """
        cdef CLengthWindow window
        cdef vector[int64_t] rows
        cdef cppbool answered
        window.has_lo = lo is not None
        window.lo = 0 if lo is None else lo
        window.has_hi = hi is not None
        window.hi = 0 if hi is None else hi
        window.hi_inclusive = hi_inclusive
        window.negate = negate
        window.points_live = points_live
        with nogil:
            answered = edge_rows_by_length(self._impl.get()[0], window, rows)
        if not answered:
            return None
        return _audit_words(rows, _native)

    def join(self, Edges other):
        """Both edge sets, concatenated.

        Returns
        -------
        Edges
            The concatenation.
        """
        return Edges.wrap(self._impl.get().join(other._impl.get()[0]),
                          self.layer_key)

    def self_pairs(self, str faces, int64_t d, bint inclusive, str metric,
                   double angle_limit, str zero_distance,
                   int64_t min_projection, int64_t max_projection,
                   bint whole_edges, bint wide, *, bint _native=False):
        """A single-layer positive check of these edges, as marker columns.

        Parameters
        ----------
        faces : {"material", "empty"}
            Across which side both edges of a pair face each other: width
            is material, space empty.
        d : int
            The rule value in dbu, at least 0.
        inclusive : bool
            ``<=`` rather than ``<``: the value plus one dbu.
        metric, angle_limit, zero_distance, min_projection, max_projection, whole_edges, wide
            As :meth:`Region.distance_pairs`.

        Returns
        -------
        numpy.ndarray
            ``(8, rows)``, as :meth:`Region.distance_pairs` answers.

        Raises
        ------
        KeyError
            For a word that is not one of the above.
        ValueError
            For a distance or an angle limit the kernels refuse.

        Notes
        -----
        EVERY EDGE IS A BODY OF ITS OWN, and nothing shields: an edge
        collection has no polygons (``bridge::edge_set_distance_pairs``).
        """
        cdef CCheckOptions options = _edge_pair_options(
            faces, faces, False, d, metric, angle_limit, zero_distance,
            min_projection, max_projection, whole_edges)
        cdef CPairColumns columns
        cdef CCompareOp op = <CCompareOp>(1 if inclusive else 0)
        with nogil:
            edge_set_distance_pairs(self._impl.get()[0], op, options, wide,
                                    columns)
        if _native:
            return _lane_pair_owner(columns, wide, False)
        return _owned_columns(columns.release(), columns.rows(), wide)

    def with_angle_family(self, str family, bint negate=False):
        """Filter an angle family using the native integer predicates."""
        cdef int32_t preset = {"ortho": 1, "diagonal": 2, "diagonal_only": 3}[family]
        if negate:
            return Edges.wrap(self._impl.get().without_angle_preset(preset), self.layer_key)
        return Edges.wrap(self._impl.get().with_angle_preset(preset), self.layer_key)

    def select(self, rows):
        """The edges at the given row positions, in this set's order.

        Parameters
        ----------
        rows : array-like
            int64 positions, strictly ascending, each below ``count()``
            (the caller checks them).

        Returns
        -------
        Edges
            Those edges (``EdgeSet::select_by_mask``).
        """
        cdef _HierColumn indices = _hier_column(rows, _h_counts)
        indices.check(not isinstance(rows, _PinnedColumn))
        return Edges.wrap(checked_edge_selection(self._impl.get()[0], indices.native.words(),
                                                 indices.count), self.layer_key)

    def merged(self, budget=None):
        """This set read with merged semantics, or None when it is merged already.

        Parameters
        ----------
        budget : int, optional
            Bytes of probes the first step ("does anything merge?") holds at
            a time; None for the default (64 MiB). 0 skips that step and
            merges a copy of every edge -- the reference the step's answer
            equals row for row.

        Returns
        -------
        Edges or None
            A new set holding the merged edges (``bridge::merged_edge_set``:
            collinear edges of one direction that touch or overlap joined,
            duplicates dropped, an edge and its reverse cancelled where they
            overlap, a zero-length edge dropped where a merged edge holds its
            point and kept once otherwise), in this set's row order where
            nothing merged; None when the merge changes no row, so the caller
            keeps this set and pays for no copy.

        Raises
        ------
        RuntimeError
            Past 2^32 - 1 edges (the C++ ``std::length_error``).
        ValueError
            For a negative budget.

        Notes
        -----
        Memory (``bridge::merged_edge_set``): the edges are read in place
        (the cache mapped, no copy) and checked line by line, one partition
        of about ``budget`` bytes of probes at a time -- nothing per edge
        when nothing merges. When some lines merge and hold at most half
        the edges, only their edges are gathered (20 B each) and merged;
        otherwise a copy of every edge (16 B) and the merge's 25 B per edge.
        The new set holds 16 B per merged edge. O(n log n).
        """
        cdef size_t check_budget = kMergeCheckBudgetBytes
        if budget is not None:
            if budget < 0:
                raise ValueError(f"merge check budget: {budget} < 0")
            check_budget = budget
        cdef unique_ptr[CEdgeSet] out
        with nogil:
            out = merged_edge_set(self._impl.get()[0], check_budget)
        if out.get() == NULL:
            return None
        return Edges.wrap(move(out), self.layer_key)

    def meeting(self, Edges other, bint keep_meeting):
        """This set's edges that share a point with ``other``'s, or share none.

        Parameters
        ----------
        other : Edges
            The argument edges, taken as they are.
        keep_meeting : bool
            True for the edges meeting some argument edge
            (``interacting``), False for the others (``not_interacting``).

        Returns
        -------
        Edges
            The kept edges, in this set's order (``bridge::edges_meeting``).

        Raises
        ------
        RuntimeError
            When the argument has more edges than one box grid indexes
            (the C++ ``std::length_error``): the caller answers otherwise.
        """
        cdef unique_ptr[CEdgeSet] out
        with nogil:
            out = edges_meeting(self._impl.get()[0], other._impl.get()[0],
                                keep_meeting)
        return Edges.wrap(move(out), self.layer_key)

    def meeting_region(self, Region other, bint keep_meeting):
        """This set's edges that share a point with a region, or share none.

        Parameters
        ----------
        other : Region
            The argument region, merged: its outline and its material
            both count.
        keep_meeting : bool
            True for the edges meeting it (``interacting``), False for
            the others (``not_interacting``).

        Returns
        -------
        Edges
            The kept edges, in this set's order
            (``bridge::edges_meeting_region``).

        Raises
        ------
        RuntimeError
            When the region has more rings, or a ring more edges, than
            one box grid indexes (the C++ ``std::length_error``): the
            caller answers otherwise.
        """
        cdef unique_ptr[CEdgeSet] out
        with nogil:
            out = edges_meeting_region(self._impl.get()[0],
                                       other._impl.get()[0], keep_meeting)
        return Edges.wrap(move(out), self.layer_key)

    def covered(self, Edges other, str relation, bint keep_related):
        """This set's edges by how they lie along ``other``'s.

        Parameters
        ----------
        other : Edges
            The argument edges, MERGED by the caller (as this set is).
        relation : {"covered", "sharing"}
            ``"covered"``: an edge lying wholly on one argument edge
            (``inside``). ``"sharing"``: an edge sharing a positive length
            with an argument edge, or crossed properly by one
            (``not_outside``).
        keep_related : bool
            True for the edges the relation holds for, False for the
            others (``not_inside``, ``outside``).

        Returns
        -------
        Edges
            The kept edges, in this set's order (``bridge::edges_by_cover``).

        Raises
        ------
        ValueError
            For a relation not named above.
        RuntimeError
            When the argument has more edges than one box grid indexes
            (the C++ ``std::length_error``): the caller answers otherwise.
        """
        cdef unique_ptr[CEdgeSet] out
        cdef int code
        # the codes of bridge::EdgeCover
        if relation == "covered":
            code = 0
        elif relation == "sharing":
            code = 1
        else:
            raise ValueError(f"unknown edge cover relation {relation!r}")
        cdef CEdgeCover which = <CEdgeCover>code
        with nogil:
            out = edges_by_cover(self._impl.get()[0], other._impl.get()[0],
                                 which, keep_related)
        return Edges.wrap(move(out), self.layer_key)

    def boolean(self, Edges other, str op):
        """``self & other`` or ``self - other`` of two edge sets.

        Parameters
        ----------
        other : Edges
            The second operand.
        op : {"and", "not"}
            Which boolean.

        Returns
        -------
        Edges
            The parts of this set's edges that lie on ``other``'s edges
            (``"and"``) or on none of them (``"not"``), each operand read
            as its own signed cover of every line, running this set's way
            (``bridge::edge_sets_boolean``).

        Raises
        ------
        ValueError
            For an ``op`` that is not one of the two.
        """
        cdef int code = _EDGE_BOOLEAN_KEEP.get(op, -1)
        if code < 0:
            raise ValueError(f"boolean: op is 'and' or 'not', not {op!r}")
        cdef CEdgeBooleanKeep keep = <CEdgeBooleanKeep>code
        cdef unique_ptr[CEdgeSet] out
        with nogil:
            out = edge_sets_boolean(self._impl.get()[0], other._impl.get()[0],
                                    keep)
        return Edges.wrap(move(out), self.layer_key)

    def two_layer_pairs(self, Edges partner, str subject_faces,
                        str partner_faces, int64_t d, bint inclusive,
                        str metric, double angle_limit, str zero_distance,
                        int64_t min_projection, int64_t max_projection,
                        bint whole_edges, bint wide, *, bint _native=False):
        """A two-layer positive check of these edges against ``partner``.

        Parameters
        ----------
        partner : Edges
            The other edge collection.
        subject_faces, partner_faces : {"material", "empty"}
            Across which side this set's edge and the partner's edge face
            each other: ``enclosed`` is ``"empty"`` / ``"material"``,
            ``separation`` ``"empty"`` / ``"empty"``.
        d, inclusive, metric, angle_limit, zero_distance, min_projection, max_projection, whole_edges, wide
            As :meth:`self_pairs`.

        Returns
        -------
        numpy.ndarray
            ``(8, rows)``, this set's edge first, as
            :meth:`Region.distance_pairs` answers.

        Raises
        ------
        KeyError
            For a word that is not one of the above.
        ValueError
            For a distance or an angle limit the kernels refuse.

        Notes
        -----
        BOTH SETS ARE READ AS MERGED EDGES, and nothing shields
        (``bridge::edge_sets_two_layer_pairs``). Neither set is changed.
        """
        cdef CCheckOptions options = _edge_pair_options(
            subject_faces, partner_faces, True, d, metric, angle_limit, zero_distance,
            min_projection, max_projection, whole_edges)
        cdef CPairColumns columns
        cdef CCompareOp op = <CCompareOp>(1 if inclusive else 0)
        with nogil:
            edge_sets_two_layer_pairs(self._impl.get()[0],
                                      partner._impl.get()[0], op, options,
                                      wide, columns)
        if _native:
            return _lane_pair_owner(columns, wide, False)
        return _owned_columns(columns.release(), columns.rows(), wide)


include "_port_region_build.pxi"

include "_port_predicate_columns.pxi"


cdef class Region:
    """One flat-engine ``PolygonSet``.

    Notes
    -----
    Polygon ROW ORDER is hull order: row i is the i-th path that owns
    itself, holes travelling with it. :meth:`rings`, :meth:`select` and
    :meth:`count` all count the same way.
    """


    @property
    def _build_counts(self):
        # Materialize the immutable scalar reply once, on its first read.
        cdef const CFlatBuildCounts* counts
        if self._counts_result is None and self._impl.get() != NULL:
            counts = self._impl.build_counts()
            if counts != NULL:
                self._counts_result = (counts.polygons, counts.points)
        return self._counts_result

    @staticmethod
    cdef Region wrap(unique_ptr[CPolygonSet] ptr, uint32_t layer_key,
                     const CFlatBuildCounts* counts=NULL):
        cdef Region out = Region.__new__(Region)
        out._impl = CRegionHandle(move(ptr), layer_key, counts)
        out.layer_key = out._impl.layer_key()
        return out

    cdef Region _subset(self, unique_ptr[CPolygonSet] ptr):
        mark_subset_merged(ptr.get()[0], self._impl.get()[0])
        return Region.wrap(move(ptr), self.layer_key)

    @staticmethod
    def from_rings(uint32_t layer_key, x, y, sizes, bint merge=True):
        """A region over a product ring stream.

        Parameters
        ----------
        layer_key : int
            ``layer << 16 | datatype``.
        x, y, sizes : array
            The ragged stream: clockwise outers, holes as keyholes.
        merge : bool, optional
            Merge the rings (merged semantics); otherwise hold them as
            given, the ``join`` carrier.

        Returns
        -------
        Region
            The region.
        """
        cdef _RingInputs stream = _admit_stream(x, y, sizes, True, False, True)
        cdef CRegionColumns columns = _region_columns(stream)
        cdef unique_ptr[CPolygonSet] got
        with nogil:
            got = columns.from_rings(layer_key, merge)
        return Region.wrap(move(got), layer_key)

    @staticmethod
    def from_spans(uint32_t layer_key, x, y, sizes, bint clockwise=False):
        """A MERGED region over a product ring stream, read where it lies.

        Parameters
        ----------
        layer_key : int
            ``layer << 16 | datatype``.
        x, y : numpy.ndarray
            The vertices, int32 or int64 (one width for both): read in
            place, never widened.
        sizes : numpy.ndarray
            int64 vertices per ring; they must add up to ``len(x)``.
        clockwise : bool, optional
            Every ring is already wound as it is to be read (the placement
            tree's projection, ``PlacementTree.project``): hulls clockwise,
            and the holes of a cell merged in its own frame
            counter-clockwise; so no ring's area is taken. Otherwise each
            ring is turned as :meth:`from_rings` turns it.

        Returns
        -------
        Region
            The merged region: path for path what
            ``from_rings(layer_key, x, y, sizes, merge=True)`` builds.

        Raises
        ------
        TypeError
            For columns that are not int32 / int64, or of two widths.
        ValueError
            For columns that are not one-dimensional, of two lengths, a
            negative size, or sizes that do not tile the columns (checked
            in C++ before any ring is read).
        OverflowError
            For an int64 coordinate past +-2**60.

        Notes
        -----
        THE ROUTE'S READ: the int32 columns the placement tree writes
        reach the merge with no int64 copy and no ``Paths64`` of the input
        (``bridge::exact_merge_spans``).
        """
        cdef _RingInputs stream = _admit_stream(x, y, sizes, True, True, False)
        cdef CRegionColumns columns = _region_columns(stream)
        cdef CFlatBuildCounts counts
        cdef unique_ptr[CPolygonSet] got
        cdef uint64_t fallbacks_before = c_strip_merge_fallbacks()
        cdef uint64_t fallen_rings_before = c_strip_merge_fallback_rings()
        with nogil:
            got = columns.from_spans(layer_key, clockwise, counts)
        cdef Region out = Region.wrap(move(got), layer_key, &counts)
        _warn_if_strips_fell_back(fallbacks_before, fallen_rings_before, columns.rings)
        return out

    @staticmethod
    def split_spans_by_reach(uint32_t layer_key, x, y, sizes, Region partner,
                             uint64_t most_reached, bint clockwise=False,
                             str op=None, bint by_outline=True):
        """A ring stream split by what a small partner's polygons reach.

        Parameters
        ----------
        layer_key : int
            ``layer << 16 | datatype``.
        x, y, sizes : numpy.ndarray
            The ring stream, as :meth:`from_spans` reads it (int32 or int64
            vertices, read in place).
        partner : Region
            The other operand of ``-`` or ``&``, merged.
        most_reached : int
            The most rings the partner may reach for the split to be taken.
        clockwise : bool, optional
            As :meth:`from_spans`.
        op : {None, "and", "not", "near"}, optional
            None answers the split itself; ``"and"`` / ``"not"`` the
            boolean of the stream's merge with ``partner`` from it;
            ``"near"`` the merge of the reached rings alone -- the large
            operand of ``partner & stream`` / ``partner - stream`` cut to
            what the small partner can meet, every far ring left uncopied.
        by_outline : bool, optional
            With ``op``, place a ring whose box meets a partner box by the
            partner's outline (below); False reaches every such ring, the
            split by boxes alone.

        Returns
        -------
        tuple or None
            With ``op`` None, ``(far_rows, reached)``: the rings no box of
            a partner polygon meets, unmerged, one polygon per ring in
            stream order -- they share no point with the partner -- and the
            merge of the other rings, which :meth:`from_spans` over those
            rings alone gives. With ``"and"`` / ``"not"`` (and
            ``by_outline``) a ring a partner box meets but no partner edge is placed by the
            partner's outline, and only the rings across it are reached:
            ``"and"`` answers ``(pieces, view)`` as :meth:`boolean_split`
            answers ``reached & partner`` -- or, when some rings lie wholly
            inside the partner, ``(rows, False)``: those rings as they
            stand, then the pieces, UNMERGED; ``"not"`` answers ``(rows,
            None)``: the far rings as they stand, then the pieces of
            ``reached - partner`` -- UNMERGED rows, the far rows never
            copied, the rings inside the partner dropped. With ``"near"``
            the reached rings' merge, a Region (``by_outline`` is not read:
            every ring a partner box meets is reached). None when more
            than ``most_reached`` rings are reached
            (``bridge::boolean_by_reach_from_spans``).

        Raises
        ------
        TypeError, ValueError, OverflowError
            As :meth:`from_spans`.
        """
        cdef dict codes = {None: 0, "and": 1, "not": 2, "near": 3}
        if op not in codes:
            raise ValueError(f"a boolean by reach is 'and' or 'not', not {op!r}")
        cdef int32_t code = codes[op]
        cdef _RingInputs stream = _admit_stream(x, y, sizes, True, True, False, True)
        cdef CRegionColumns columns = _region_columns(stream)
        cdef unique_ptr[CPolygonSet] rows_out, view_out
        cdef cppbool taken
        cdef cppbool unmerged = False
        cdef CPolygonSet* other = partner._impl.get()
        cdef uint64_t fallbacks_before = c_strip_merge_fallbacks()
        cdef uint64_t fallen_rings_before = c_strip_merge_fallback_rings()
        with nogil:
            taken = columns.split(layer_key, clockwise, other[0], code, most_reached,
                                  by_outline, rows_out, view_out, unmerged)
        _warn_if_strips_fell_back(fallbacks_before, fallen_rings_before, columns.rings)
        if not taken:
            return None
        rows_region = Region.wrap(move(rows_out), layer_key)
        if code == 3:
            return rows_region
        if unmerged:
            return rows_region, False
        if view_out.get() == NULL:
            return rows_region, None
        return rows_region, Region.wrap(move(view_out), layer_key)

    @staticmethod
    def from_merged_rings(uint32_t layer_key, x, y, sizes):
        """A MERGED region held from rings that are a merge's answer already.

        Parameters
        ----------
        layer_key : int
            ``layer << 16 | datatype``.
        x, y, sizes : numpy.ndarray
            int64 columns: per polygon its hull clockwise, then its holes
            counter-clockwise; the polygons disjoint and apart (a merge's
            answer, placed -- the hierarchical read merge's flat view).

        Returns
        -------
        Region
            The region, flagged merged: one path per ring, the holes'
            owners and the islands' parents found by containment. No union
            runs, so rings that are NOT a merge's answer make a region whose
            merged flag is wrong.

        Raises
        ------
        ValueError
            For columns of two lengths or sizes that do not tile them.
        OverflowError
            For a coordinate past +-2**60.
        """
        cdef _RingInputs stream = _RingInputs.__new__(_RingInputs)
        stream.xi = _merged_ring_column(x, stream.x)
        stream.yi = _merged_ring_column(y, stream.y)
        stream.si = _merged_ring_column(sizes, stream.sizes)
        cdef int64_t nx = stream.xi.column.count
        cdef int64_t ny = stream.yi.column.count
        if nx != ny:
            raise ValueError(f"ring stream: x and y have {nx} and {ny} vertices")
        cdef unique_ptr[CPolygonSet] ptr
        with nogil:
            ptr = polygon_set_from_merged_rings(
                layer_key, <const int64_t*>stream.x.data(), <const int64_t*>stream.y.data(),
                <const int64_t*>stream.sizes.data(), stream.si.column.count, nx)
        return Region.wrap(move(ptr), layer_key)

    @staticmethod
    def empty(uint32_t layer_key):
        """A region holding nothing.

        Returns
        -------
        Region
            The empty region.
        """
        cdef unique_ptr[CPolygonSet] ptr
        ptr.reset(new CPolygonSet(layer_key))
        return Region.wrap(move(ptr), layer_key)

    def rings(self):
        """The polygons as a product ring stream.

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, sizes)`` int64: one clockwise ring per polygon, its
            holes stitched in as keyholes, no cut's landing rounded onto a
            sloped edge (see :meth:`vertex_keyhole_rings`, the same rings
            under a work bound).
        """
        cdef CRingStream out
        rings_from_polygon_set(self._impl.get()[0], out)
        return _export_region_rings(out)

    def vertex_keyhole_rings(self, uint64_t max_work=0):
        """The polygons as :meth:`rings`, every keyhole cut ending on a vertex.

        Parameters
        ----------
        max_work : int, optional
            The most work any one polygon joined hole by hole may take, in
            contour vertex visits (its holes x its vertices); 0, the
            default, sets no bound.

        Returns
        -------
        tuple of numpy.ndarray or None
            ``(x, y, sizes)`` int64: one clockwise ring per polygon, its
            holes joined in by cuts, as :meth:`rings`; None when a polygon
            would take more than ``max_work`` (nothing is joined past it).

        Notes
        -----
        NO LANDING IS ROUNDED, here as in :meth:`rings`: both write the
        stream of ``ring_stream`` with vertex cuts (``bridge/rings.cpp``).
        A polygon whose cuts all land on the grid (no holes, or no edge
        sloped other than at 45 degrees) keeps the row cuts from each
        hole's leftmost vertex. A polygon with a hole and an edge at any
        other angle is joined by cuts that end on a vertex, exactly on an
        edge, or at an end of the sloped edge they meet; a hole whose row
        cut would land strictly between two grid points is joined to a
        contour vertex instead. So the ring merged again is the polygon
        exactly -- what a reader that takes one ring per polygon and merges
        it back (the hierarchical context pass) needs. The one difference
        from :meth:`rings` is the bound: past ``max_work`` this returns
        None, where :meth:`rings` has no bound. Cost: O(holes x vertices)
        for each polygon joined hole by hole, plus the stream (16 B per
        vertex, 8 B per ring).
        """
        cdef CRingStream out
        if not vertex_keyhole_rings_from_polygon_set(self._impl.get()[0], out, max_work):
            return None
        return _export_region_rings(out)

    def hull_and_hole_rings(self):
        """The polygons as a ring stream with no hole stitched.

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, sizes)`` int64: per polygon, in row order, its hull
            clockwise, then each of its holes as a ring of its own,
            counter-clockwise (wound against the hull). Read back by
            ``Region.from_spans(key, x, y, sizes, clockwise=True)``, which
            takes every ring as it is wound, it is these polygons' merge.

        Notes
        -----
        NO KEYHOLE TO RE-MERGE: a hole stitched into its hull and merged
        again is lost where its corners touch other holes -- the union files
        it as a polygon of its own, of negative area, which the merge drops
        -- and the hull comes back filled. Here a hole is a ring the union
        reads as one. Memory: the stream, 16 B per vertex and 8 B per ring,
        as :meth:`rings`; each C++ column is freed once copied.
        """
        cdef CRingStream out
        hull_and_hole_rings_from_polygon_set(self._impl.get()[0], out)
        return _export_region_rings(out)

    def exportable(self):
        """Whether :meth:`rings` can stitch every hole into its hull.

        Returns
        -------
        bool
            False when a hole's cut meets no edge of its own hull -- the
            hole is not inside it, and ``rings`` would refuse.
        """
        return rings_exportable(self._impl.get()[0], NULL)

    def with_stranded_holes_placed(self):
        """This region with each hull routed through a hole corner it misses.

        A hole the export cannot place (``exportable`` is False) can have a
        corner just outside its hull, within the pixel of a hull edge that
        the reference's snapping bends through that corner: that corner is
        inserted into the hull edge. A hole still not placed after that --
        one filed under one hull while it lies across two hulls that touch
        at a point -- is placed by merging its polygon, and every polygon
        whose box touches it, again under the positive fill rule (not for a
        region carrying output properties). Asked only after
        ``exportable`` said no.

        Returns
        -------
        Region or None
            A new region with those corners inserted and those polygons
            merged again, or None when neither was done; this one is not
            changed.
        """
        cdef unique_ptr[CPolygonSet] placed = with_stranded_holes_placed(
            self._impl.get()[0])
        if placed.get() == NULL:
            return None
        return Region.wrap(move(placed), self.layer_key)

    def count(self):
        """How many polygons.

        Returns
        -------
        int
            The hull count.
        """
        return polygon_count(self._impl.get()[0])

    def build_counts(self):
        """Counts recorded by a span build, without scanning the result.

        Returns
        -------
        tuple or None
            Hulls and all ring vertices, or None for other builders.
        """
        return self._build_counts

    def vertex_count(self):
        """How many vertices, every ring counted -- the edges of its rings.

        Returns
        -------
        int
            The vertex count; one pass over the rings, no allocation.
        """
        return ring_vertex_count(self._impl.get()[0])

    def is_empty(self):
        """Whether the region holds no path at all.

        Returns
        -------
        bool
            True for an empty region; one pass-free check.
        """
        return self._impl.get().path_count() == 0

    def bbox(self):
        """The bounding box in dbu.

        Returns
        -------
        tuple or None
            ``(min_x, min_y, max_x, max_y)``, or None when empty.
        """
        cdef CBBox box = self._impl.get().bbox()
        if box.is_empty():
            return None
        return (box.min_x, box.min_y, box.max_x, box.max_y)

    def area(self):
        """The covered area, dbu squared.

        Returns
        -------
        float
            The total area.
        """
        return self._impl.get().total_area_dbu2()

    def exact_area(self):
        """The exact covered area of this MERGED region, square dbu.

        Returns
        -------
        int or None
            Per polygon, its hull's doubled shoelace less its holes',
            floored to half, summed (``bridge::exact_area_dbu2``) -- the
            product's area reduction over the same polygons. None when the
            region has no topology or the total exceeds int64.

        Notes
        -----
        A merged region's polygons share no area, so this is the area of
        the point set. Work O(vertices) in C++; nothing is copied.
        """
        cdef int64_t area = 0
        if not exact_area_dbu2(self._impl.get()[0], area):
            return None
        return int(area)

    def window_areas(self, origin, count, size, step, *, bint _native=False):
        """Twice this MERGED region's area inside every window of a grid.

        Parameters
        ----------
        origin : tuple of int
            The first window's lower left corner, dbu.
        count : tuple of int
            ``(nx, ny)``, each at least 1.
        size, step : tuple of int
            The window and the pitch, dbu; ``0 < step <= size``.

        Returns
        -------
        numpy.ndarray or None
            int64, shape ``(nx, ny)``: window ``(i, j)``, whose lower left
            corner is ``origin + (i * step_x, j * step_y)``, holds twice the
            region's area inside it, square dbu
            (``bridge::window_twice_areas``). None when the region has no
            topology, the grid is malformed or too large, or a value leaves
            int64.

        Notes
        -----
        Exact on rectilinear polygons; a sloped edge's share is rounded once
        per window. Work per edge: the columns it spans times the rows it
        passes through; memory 48 B per window per thread, nothing per
        polygon.
        """
        cdef CWindowGrid grid
        cdef vector[int64_t] twice
        cdef cppbool answered
        grid.ox, grid.oy = int(origin[0]), int(origin[1])
        grid.nx, grid.ny = int(count[0]), int(count[1])
        grid.sw, grid.sh = int(size[0]), int(size[1])
        grid.px, grid.py = int(step[0]), int(step[1])
        with nogil:
            answered = window_twice_areas(self._impl.get()[0], grid, twice)
        if not answered:
            return None
        if _native:
            return numpy_column_v1(None, take_result(twice))
        return _copy64(twice).reshape(grid.nx, grid.ny)

    def select(self, rows):
        """The polygons at the given rows.

        Parameters
        ----------
        rows : array-like
            Row positions.

        Returns
        -------
        Region
            The selection, holes included.
        """
        cdef _HierColumn indices = _hier_column(_p2_current_column(rows), _h_int64)
        indices.check(not isinstance(rows, _PinnedColumn))
        return self._subset(select_polygons(self._impl.get()[0], indices.native.words(), indices.count))

    def extent_rows(self, str which, lo, hi, bint hi_inclusive, bint negate, *, bint _native=False):
        """The rows whose bounding box measures inside (or outside) a window.

        Parameters
        ----------
        which : {"width", "height", "min", "max"}
            The box's x extent, its y extent, or the smaller or the larger
            of the two.
        lo, hi : int or None
            The window's bounds in dbu, inside int64; None drops the term.
        hi_inclusive : bool
            The exact form: ``extent <= hi`` instead of ``extent < hi``.
        negate : bool
            The ``without_`` form: the rows outside the window.

        Returns
        -------
        numpy.ndarray
            int64 row positions (hull order, as :meth:`select` takes
            them), ascending.

        Raises
        ------
        ValueError
            For a measure that is not one of the four.

        Notes
        -----
        One pass over the paths, the hull's box being the polygon's
        (``bridge::polygon_rows_by_extent``); 8 B per kept row, nothing per
        polygon read.
        """
        cdef int code = _BOX_EXTENT.get(which, -1)
        if code < 0:
            raise ValueError(f"extent_rows: which is one of "
                             f"{sorted(_BOX_EXTENT)}, not {which!r}")
        cdef CBoxExtent extent = <CBoxExtent>code
        cdef cppbool has_lo = lo is not None
        cdef cppbool has_hi = hi is not None
        cdef int64_t low = 0 if lo is None else lo
        cdef int64_t high = 0 if hi is None else hi
        cdef vector[int64_t] rows
        with nogil:
            rows = polygon_rows_by_extent(self._impl.get()[0], extent, has_lo,
                                          low, has_hi, high, hi_inclusive,
                                          negate)
        return _audit_words(rows, _native)

    def rows_of(self, Region subset, *, bint _native=False):
        """Where the polygons of a selection of this region sit in it.

        Parameters
        ----------
        subset : Region
            A selection of this region's polygons.

        Returns
        -------
        numpy.ndarray
            int64, one row (hull order) per polygon of ``subset``, in its
            order; -1 for a polygon that is not one of this region's.
        """
        cdef vector[int64_t] rows = subset_rows(self._impl.get()[0],
                                                subset._impl.get()[0])
        return _audit_words(rows, _native)

    def selection_rows(self, Region subset, *, bint _native=False):
        """The rows of this region a selection of it kept, ascending.

        Parameters
        ----------
        subset : Region
            A selection of this region's polygons.

        Returns
        -------
        numpy.ndarray or None
            int64 rows (hull order), ascending, each once; None when a
            polygon of ``subset`` is not one of this region's.
        """
        cdef cppbool found = False
        cdef vector[int64_t] rows
        with nogil:
            rows = selection_rows(self._impl.get()[0], subset._impl.get()[0], found)
        if not found:
            return None
        return _audit_words(rows, _native)

    def rows_near(self, Region partner, *, bint _native=False):
        """The polygons of this MERGED region that may meet a partner's.

        Parameters
        ----------
        partner : Region
            A merged region.

        Returns
        -------
        numpy.ndarray
            int64 rows (hull order), ascending: every polygon but those whose
            box shares no point with the box of any partner polygon, which
            therefore share no point with the partner
            (``bridge::polygon_rows_near``; a holed polygon counts as near).
        """
        cdef vector[int64_t] rows = polygon_rows_near(self._impl.get()[0],
                                                      partner._impl.get()[0])
        return _audit_words(rows, _native)

    def rows_in_reach(self, Region partner, int64_t reach, int64_t most=-1,
                      bint whole_clusters=True, int64_t sloped_reach=-1, *, bint _native=False):
        """The rows a partner's edges reach, and those the merge joins to them.

        Parameters
        ----------
        partner : Region
            The other layer of a two-layer distance check.
        reach : int
            How far, in dbu: every edge of ``partner`` reaches the rows
            whose box meets that edge's box grown by ``reach``.
        most : int, optional
            When >= 0, a partner reaching more than ``most`` rows is
            answered as reaching every row, the pass stopping there (no
            clustering): the answer to "more than ``most``?" for the cost
            of the box test. -1 (the default) asks no such question.
        whole_clusters : bool, optional
            False returns the reached rows, and the rows that can cross
            their sloped edges near the partner, without the rest the
            merge joins to them: their merge covers, within the reach of
            the partner's edges, exactly what the whole merge covers, with
            its edges there where the whole merge's lie -- up to a dbu
            where the union clamps a crossing into a scanbeam that far
            rows' vertices make (``bridge::rows_within_reach``).
        sloped_reach : int, optional
            The reach of a sloped partner edge, when >= 0; -1 (the
            default) is ``reach``. A square-metric check passes its value
            times sqrt(2), rounded up, plus one: its region around a
            sloped edge reaches that far along an axis.

        Returns
        -------
        numpy.ndarray
            int64 rows (hull order), ascending. With ``whole_clusters``:
            the reached rows and every row the merge puts in one cluster
            with one of them, so that merging only these gives, polygon
            for polygon, what merging all of them gives there. Without:
            the reached rows and the rows whose box meets one of their
            sloped edges' boxes in the reach, whose merge is the whole
            merge within the reach only. Either way every row once more
            than ``most`` are reached (``bridge::rows_within_reach``).

        Raises
        ------
        ValueError
            For a negative reach.
        """
        cdef vector[int64_t] rows = rows_in_reach(self._impl.get()[0],
                                                  partner._impl.get()[0],
                                                  reach, most, whole_clusters,
                                                  sloped_reach)
        return _audit_words(rows, _native)

    def near_partner_edges(self, Region partner, int64_t reach,
                           int64_t sloped_reach=-1, int64_t most_vertices=-1):
        """The polygons of this MERGED region a partner's edges reach, whole.

        Parameters
        ----------
        partner : Region
            The other layer of a two-layer distance check.
        reach : int
            dbu: a polygon is kept when its box meets the box of a partner
            edge grown by ``reach``.
        sloped_reach : int, optional
            The growth of a sloped partner edge's box, when >= 0; -1 (the
            default) is ``reach`` (see :meth:`rows_in_reach`).
        most_vertices : int, optional
            When >= 0, reached hulls of more than this many vertices in all
            answer None, the pass stopping there. -1 (the default) asks no
            bound.

        Returns
        -------
        Region or None
            The kept polygons as they stand, holes with their hulls, in
            this region's order and flagged merged as it is; None when the
            selection decides nothing (past ``most_vertices``, a region carrying
            properties or source provenance, a partner past a box grid) and
            the whole region is to be read
            (``bridge::polygons_near_partner_edges``).

        Raises
        ------
        ValueError
            For a negative reach.

        Notes
        -----
        Memory: 1 B per path of this region and 40 B per partner edge,
        transient, then the kept polygons' copy.
        """
        cdef unique_ptr[CPolygonSet] kept
        with nogil:
            kept = polygons_near_partner_edges(self._impl.get()[0],
                                               partner._impl.get()[0], reach,
                                               sloped_reach, most_vertices)
        if kept.get() == NULL:
            return None
        return self._subset(move(kept))

    def labels_from_rings(self, x, y, sizes, ring_labels, *, bint _native=False):
        """A label per polygon of this merged region, read from its source rings.

        Parameters
        ----------
        x, y, sizes : array-like
            The ring stream this region was merged from (product
            convention), int64-compatible.
        ring_labels : array-like
            int64, one label per ring -- a net id: rings that touch carry
            one label.

        Returns
        -------
        numpy.ndarray
            int64, one label per polygon row (hull order): that of a ring
            whose closed area holds one of the polygon's vertices
            (``bridge::polygon_labels_from_rings``).

        Raises
        ------
        ValueError
            For sizes that do not tile the stream, or a label count other
            than the ring count.
        ArithmeticError
            When some polygon's every vertex misses every ring (a merge
            that rounded them all).
        OverflowError
            For more rings than one box index holds.
        """
        cdef _PredicateRings stream = _predicate_rings(x, y, sizes, True, False)
        cdef _HierColumn ring_ids = _hier_column(ring_labels, _h_int64)
        ring_ids.check(not isinstance(ring_labels, _PinnedColumn))
        if <size_t>ring_ids.count != stream.counts.size():
            raise ValueError("labels_from_rings: one label per ring")
        cdef vector[int64_t] labels
        with nogil:
            labels = polygon_labels_from_rings(self._impl.get()[0], stream.x.data(), stream.y.data(),
                                               stream.counts.data(), stream.counts.size(), stream.x.size(),
                                               ring_ids.native.words())
        return _audit_words(labels, _native)

    def boolean(self, Region other, str op):
        """A two-operand boolean.

        Parameters
        ----------
        other : Region
            The second operand.
        op : {"and", "not", "or", "xor", "join"}
            Which one; ``join`` concatenates without merging.

        Returns
        -------
        Region
            The answer, merged.

        Notes
        -----
        NOT THE GEOMETRY CORE'S BooleanEngine: that one tiles above 2,048
        items and a stitched seam can leave vertices in the rings. The
        four booleans run the exact clustered union of
        ``src/kernel/bridge/exact.hpp`` instead.
        """
        cdef CPolygonSet* me = self._impl.get()
        cdef CPolygonSet* it = other._impl.get()
        cdef dict codes = {"and": 1, "not": 2, "or": 3, "xor": 4}
        if op in codes:
            return Region.wrap(boolean_exact(me[0], it[0], codes[op]),
                               self.layer_key)
        if op == "join":
            return Region.wrap(me.join(it[0]), self.layer_key)
        raise ValueError(f"unknown boolean {op!r}")

    def join_consumed(self, Region other):
        """``boolean(other, "join")``, both operands released into the answer.

        Parameters
        ----------
        other : Region
            The second operand; it may be this region itself.

        Returns
        -------
        Region
            The same polygons in the same order, holes and properties as
            ``boolean(other, "join")`` answers.

        Notes
        -----
        FOR OPERANDS MADE FOR THE JOIN ALONE: each operand's paths are moved
        into the answer and the operand is emptied, so the geometry is held
        once where the copying join held it twice (both operands and the
        answer). Never for a region a layer still holds -- after the call
        both operands are empty.
        """
        cdef CPolygonSet* me = self._impl.get()
        cdef vector[CPolygonSet*] others
        others.push_back(other._impl.get())
        return Region.wrap(me.join_many(others, True), self.layer_key)

    def join_apart(self, Region other):
        """Two merged regions that never touch, side by side, still merged.

        Parameters
        ----------
        other : Region
            The second region; it must share no point with this one (the
            caller's guarantee -- not checked).

        Returns
        -------
        Region
            Both regions' polygons, holes kept as they are, flagged merged
            when both operands are: the merge of two regions apart is their
            concatenation, so nothing is merged again.

        Notes
        -----
        NO RING EXPORT: the paths and their hole links are copied as they
        are. Re-merging the stitched rings of :meth:`rings` instead can fill
        a hole whose corners are polygons kissing at a point. Costs one copy
        of both operands' paths.
        """
        cdef CPolygonSet* me = self._impl.get()
        cdef CPolygonSet* it = other._impl.get()
        cdef bint merged = me.is_merge_normalized() and it.is_merge_normalized()
        cdef Region out = Region.wrap(me.join(it[0]), self.layer_key)
        if merged:
            # the subset flag's rule holds for a join of disjoint merged sets
            mark_subset_merged(out._impl.get()[0], me[0])
        return out

    def boolean_split(self, Region other, str op):
        """A two-operand boolean, and its merged view where that differs.

        Parameters
        ----------
        other : Region
            The second operand.
        op : {"and", "not", "or", "xor"}
            Which one.

        Returns
        -------
        tuple
            ``(pieces, merged)``: the pieces -- KLayout's answer, which
            keeps pieces touching at a point apart -- and the same pieces
            stitched where they touch, which a merged-semantics reader
            must see; ``merged`` is None when the pieces are their own
            merged view.
        """
        cdef dict codes = {"and": 1, "not": 2, "or": 3, "xor": 4}
        if op not in codes:
            raise ValueError(f"unknown boolean {op!r}")
        cdef int32_t code = codes[op]
        cdef CPolygonSet* me = self._impl.get()
        cdef CPolygonSet* it = other._impl.get()
        cdef pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] got
        # Only reads both operands (kept alive by self and other).
        with nogil:
            got = boolean_exact_split(me[0], it[0], code)
        pieces = Region.wrap(move(got.first), self.layer_key)
        if got.second.get() == NULL:
            return pieces, None
        return pieces, Region.wrap(move(got.second), self.layer_key)

    def is_rectilinear(self):
        """Whether every polygon has only horizontal and vertical edges.

        Returns
        -------
        bool
            True when no polygon is non-rectilinear.
        """
        cdef unique_ptr[CPolygonSet] sloped = self._impl.get().non_rectilinear()
        return polygon_count(sloped.get()[0]) == 0

    def merged(self):
        """This region merged, by one exact untiled union.

        Returns
        -------
        Region
            A new merged region; this one is not changed.
        """
        return Region.wrap(merged_exact(self._impl.get()[0]), self.layer_key)

    def boolean_tiled(self, Region other, str op):
        """A boolean by the geometry core's own tiled BooleanEngine.

        Returns
        -------
        Region
            The answer. For measurement against :meth:`boolean` only.
        """
        cdef CPolygonSet* me = self._impl.get()
        cdef CPolygonSet* it = other._impl.get()
        if op == "and":
            return Region.wrap(me.boolean_and(it[0]), self.layer_key)
        if op == "not":
            return Region.wrap(me.boolean_not(it[0]), self.layer_key)
        if op == "or":
            return Region.wrap(me.boolean_or(it[0]), self.layer_key)
        return Region.wrap(me.boolean_xor(it[0]), self.layer_key)

    def merged_tiled(self):
        """This region merged IN PLACE by the geometry core's own tiled merge.

        Returns
        -------
        Region
            ``self``. For measurement against :meth:`merged` only: the
            route never calls it (a stitched seam can leave vertices).
        """
        self._impl.get().ensure_merge_normalized()
        return self

    def holes(self):
        """The holes, as polygons.

        Returns
        -------
        Region
            One positive polygon per hole, unmerged (not flagged merged).

        Notes
        -----
        NOT THE GEOMETRY CORE'S ``PolygonSet::holes``, which copies each
        hole path as it stands: a negative ring that owns itself, read
        inside out by everything after it (``holes().sized(+d)`` shrank).
        """
        cdef CPolygonSet* me = self._impl.get()
        cdef unique_ptr[CPolygonSet] got
        with nogil:
            got = holes_exact(me[0])
        return Region.wrap(move(got), self.layer_key)

    def sized(self, int64_t dx, int64_t dy, int32_t mode):
        """This MERGED region offset by whole dbu, answered merged.

        Parameters
        ----------
        dx, dy : int
            The offsets in dbu, already rounded; equal for ``sized(d)``,
            both negative for a shrink.
        mode : int
            The corner mode: 0 diamond, 1 octagon, 2 square, 3 acute,
            4 no_limit (``bridge/sizer.hpp``).

        Returns
        -------
        tuple
            ``(rows, refusal)``: the sized rows -- overlaps fused, rows
            touching at a point kept apart, as KLayout's sizing answers
            them -- and 0; or None and the reason this sizer did not
            answer (1 mixed signs, 2 coordinate range, 3 a shrink without
            polygon owners), which the caller counts before taking the
            sizing another way.
        """
        cdef int32_t refusal = 0
        cdef CPolygonSet* me = self._impl.get()
        cdef unique_ptr[CPolygonSet] got
        # Only reads the operand (kept alive by self).
        with nogil:
            got = sized_exact(me[0], dx, dy, mode, &refusal)
        if got.get() == NULL:
            return None, refusal
        return Region.wrap(move(got), self.layer_key), 0

    def with_holes(self, int64_t lo, int64_t hi, bint negate):
        """Polygons by hole count, ``lo <= count <= hi``.

        Returns
        -------
        Region
            The selection, or its complement with ``negate``.
        """
        if negate:
            return self._subset(self._impl.get().without_holes(lo, hi))
        return self._subset(self._impl.get().with_holes(lo, hi))

    def with_area(self, double lo, double hi):
        """Polygons whose integer area ``A`` (the floored half of the doubled
        shoelace, hull less holes) lies in ``lo <= A < hi``.

        Parameters
        ----------
        lo, hi : float
            The window in dbu**2, ``lo <= hi``; integers below 2**53 are exact.

        Returns
        -------
        Region
            The selection.
        """
        return self._subset(self._impl.get().with_area(lo, hi))

    def with_area_ratio(self, double lo, double hi, bint negate):
        """Polygons by bbox-area over area, both bounds inclusive.

        Returns
        -------
        Region
            The selection, or its complement with ``negate``.
        """
        if negate:
            return self._subset(self._impl.get().without_area_ratio(lo, hi))
        return self._subset(self._impl.get().with_area_ratio(lo, hi))

    def with_bbox_aspect_ratio(self, double lo, double hi, bint negate):
        """Polygons by bbox longer-over-shorter side, both inclusive.

        Returns
        -------
        Region
            The selection, or its complement with ``negate``.
        """
        if negate:
            return self._subset(
                self._impl.get().without_bbox_aspect_ratio(lo, hi))
        return self._subset(self._impl.get().with_bbox_aspect_ratio(lo, hi))

    def ongrid(self, int64_t gx, int64_t gy):
        """The vertices off the grid, as point edges.

        Parameters
        ----------
        gx, gy : int
            Grid in dbu; zero switches an axis off.

        Returns
        -------
        Edges
            One degenerate edge per offending vertex.
        """
        return Edges.wrap(self._impl.get().ongrid(gx, gy), self.layer_key)

    def corners(self, double lo, double hi, bint negate):
        """The corners whose interior angle is in ``[lo, hi)``.

        Parameters
        ----------
        lo, hi : float
            Degrees, interior angle: 90 a convex right corner, 270 a
            concave one.
        negate : bool
            The corners outside the window.

        Returns
        -------
        tuple of Edges
            ``(incoming, outgoing)`` in the geometry core's direction --
            one row per corner, row i of each forming one corner.
        """
        cdef CCornerOptions options
        options.min_angle_deg = lo if lo > 0.0 else 0.0
        options.max_angle_deg = hi if hi > 0.0 else 0.0
        options.absolute = False
        options.negative = negate
        options.interior_angle_mode = True
        options.half_open_max = True
        cdef pair[unique_ptr[CEdgeSet], unique_ptr[CEdgeSet]] got = \
            corner_edge_pairs(self._impl.get()[0], options)
        return (Edges.wrap(move(got.first), self.layer_key),
                Edges.wrap(move(got.second), self.layer_key))

    def interacting(self, other, int64_t lo, int64_t hi, bint negate):
        """Polygons by how many of ``other``'s they interact with.

        Parameters
        ----------
        other : Region or Edges
            The second operand.
        lo, hi : int
            The count window, both inclusive.
        negate : bool
            The ``not_interacting`` form.

        Returns
        -------
        Region
            The selection.
        """
        cdef CPolygonSet* me = self._impl.get()
        cdef Region region
        cdef Edges edges
        if isinstance(other, Region):
            region = <Region>other
            if negate:
                return Region.wrap(
                    me.not_interacting(region._impl.get()[0], lo, hi),
                    self.layer_key)
            return Region.wrap(
                me.interacting(region._impl.get()[0], lo, hi),
                self.layer_key)
        edges = <Edges?>other
        if negate:
            return Region.wrap(
                me.not_interacting(edges._impl.get()[0], lo, hi),
                self.layer_key)
        return Region.wrap(me.interacting(edges._impl.get()[0], lo, hi),
                           self.layer_key)

    def interacting_device(self, Region other, int64_t lo, int64_t hi,
                           bint negate, int64_t budget, int64_t minimum,
                           int64_t min_join=16384):
        """:meth:`interacting` against a region, on the device lane, or None.

        Parameters
        ----------
        other : Region
            The argument.
        lo, hi : int
            The count window, both inclusive.
        negate : bool
            The ``not_interacting`` form.
        budget, minimum : int
            The lane's options for the call, as a net extraction gets
            them (``davinci._cppgpu.relations_request``): the host bytes
            it may pin and the smallest stack it takes; ``minimum`` 0
            keeps the call here.
        min_join : int, optional
            The fewest rings of both regions the device takes (a net
            extraction's ``lane_min_join_rings``: below it a join costs
            more on the device than here); tests pass 0.

        Returns
        -------
        Region or None
            The same selection :meth:`interacting` answers, found by the
            nets' device join (``api/relation_lane.hpp``); None where the
            lane does not take the pair (either region not merged or with
            a hole, a coordinate outside +-2**29, the lane's admission),
            so the caller calls :meth:`interacting`.
        """
        cdef unique_ptr[CPolygonSet] got = c_interacting_on_device(
            self._impl.get()[0], other._impl.get()[0], lo, hi, negate,
            budget, minimum, min_join, 0)
        if got.get() == NULL:
            return None
        return Region.wrap(move(got), self.layer_key)

    def covering(self, Region other, int64_t lo, int64_t hi, bint negate):
        """Polygons by how many of ``other``'s they wholly cover.

        Parameters
        ----------
        other : Region
            The argument, merged.
        lo, hi : int
            The count window, both inclusive, ``0 <= lo <= hi``.
        negate : bool
            The ``not_covering`` form: the polygons the window rejects.

        Returns
        -------
        Region
            The selection: copies of this region's polygons, in its order.

        Notes
        -----
        ``filtering/polygon_relation``'s cover count: an argument polygon
        counts for a polygon of this (merged) region when the two share
        area and none of it lies outside this region; a polygon sharing
        area with an argument polygon that sticks out of the region, or
        that also shares area with another of its polygons, covers nothing
        (count 0). Pairs found by the boolean engine's intersection of the
        two edge sets, so a polygon that only touches the argument is no
        pair at all. Memory: the pair list (8 B a pair), the protrusion
        flags (1 B an argument polygon) and the answer's polygons.
        """
        cdef CPolygonSet* me = self._impl.get()
        if negate:
            return Region.wrap(me.not_covering(other._impl.get()[0], lo, hi),
                               self.layer_key)
        return Region.wrap(me.covering(other._impl.get()[0], lo, hi),
                           self.layer_key)

    def sharing_area(self, Region other, bint negate):
        """Polygons by whether they share AREA with ``other``.

        Parameters
        ----------
        other : Region
            The second operand, merged.
        negate : bool
            False: the polygons sharing non-zero area with ``other``
            (``not_outside``). True: the polygons sharing none
            (``outside``) -- a polygon that only touches ``other`` along an
            edge or at a point is in this answer.

        Returns
        -------
        Region
            The selection: copies of this region's polygons, in its order.

        Notes
        -----
        The rows :meth:`rows_sharing_area` answers, selected; where it
        decides nothing, the geometry core's relation: a uniform grid over
        ``other``'s rings, then each polygon of this region, in parallel,
        tested exactly against the rings its box meets; memory, the grid
        (one entry per ring per cell it covers) plus the answer's polygons.
        """
        cdef CPolygonSet* me = self._impl.get()
        rows = self.rows_sharing_area(other, negate)
        if rows is not None:
            return self.select(rows)
        if negate:
            return Region.wrap(me.outside(other._impl.get()[0]),
                               self.layer_key)
        return Region.wrap(me.not_outside(other._impl.get()[0]),
                           self.layer_key)

    def rows_sharing_area(self, Region other, bint negate, *, bint _native=False):
        """The rows of the polygons sharing AREA with ``other``, or none.

        Parameters
        ----------
        other : Region
            The second operand, merged.
        negate : bool
            False: the rows sharing non-zero area with ``other``
            (``not_outside``); True: those sharing none (``outside``).

        Returns
        -------
        numpy.ndarray or None
            int64 rows (hull order), ascending -- or None when this test
            decides nothing (either region not flagged merged, or past a box
            grid's limit), and :meth:`sharing_area` asks the geometry core's
            relation instead.

        Notes
        -----
        ``bridge::rows_sharing_area``: under the reference tool's grid rule
        (crossings off the grid rounded onto it, the edges near them bent),
        a rectilinear polygon by its edges and one inner point against the
        polygons of ``other`` near it, any other polygon by one intersection
        with the paths of ``other`` near it. On a
        GF180 caravel (caravel_180014fb, deep) the relation answered
        ``main_contact.not_outside(comp)`` -- 8.2 million merged contacts
        -- in 5,336-5,435 CPU-s, this in 18-20. Memory: 1 B per path and
        8 B per hole of this region while it runs, the box grid over
        ``other``'s polygons and an edge index per polygon of it with more
        than 64 edges; 8 B per answer row.
        """
        cdef vector[int64_t] rows
        cdef cppbool decided
        cdef CPolygonSet* me = self._impl.get()
        cdef CPolygonSet* it = other._impl.get()
        with nogil:
            decided = rows_sharing_area(me[0], it[0], negate, rows)
        if not decided:
            return None
        return _audit_words(rows, _native)

    def rows_sharing_area_device(self, Region other, bint negate, int64_t budget, int64_t minimum,
                                 int64_t min_join=16384, *, bint _native=False):
        """:meth:`rows_sharing_area` with the device lane's candidates, or None.

        Parameters
        ----------
        other : Region
            The second operand, merged.
        negate : bool
            False: the rows sharing non-zero area with ``other``
            (``not_outside``); True: those sharing none (``outside``).
        budget, minimum : int
            The lane's options for the call, as a relation gets them
            (``davinci._cppgpu.relations_request``): the host bytes it may
            pin and the smallest stack it takes; ``minimum`` 0 keeps the
            call here.
        min_join : int, optional
            The fewest rings of both regions the device takes (a net
            extraction's ``lane_min_join_rings``); tests pass 0.

        Returns
        -------
        numpy.ndarray or None
            The rows :meth:`rows_sharing_area` answers, byte for byte; None
            where the lane does not take the pair (either region not
            merged, empty or with a ring of fewer than three vertices,
            holes the lane does not take, a coordinate outside +-2**29,
            the lane's admission) or the area test decides nothing, so the
            caller calls :meth:`rows_sharing_area`.

        Notes
        -----
        ``bridge::rows_sharing_area_on_device``: the polygon pairs sharing
        a POINT are the nets' device join (as for
        :meth:`interacting_device`); only the receiver polygons in a pair
        are decided, by the area test of :meth:`rows_sharing_area` itself
        with ``other`` read whole, and the rest share no area (sharing area
        is sharing a point, and that test answers "shares" only for a
        polygon holding a point of ``other``). Memory: the join's columns
        and stack, released before the test; then the test's own.
        """
        cdef vector[int64_t] rows
        cdef cppbool decided
        cdef CPolygonSet* me = self._impl.get()
        cdef CPolygonSet* it = other._impl.get()
        with nogil:
            decided = rows_sharing_area_on_device(me[0], it[0], negate, budget, minimum, min_join, 0, rows)
        if not decided:
            return None
        return _audit_words(rows, _native)

    def to_edges(self):
        """Every edge of every polygon.

        Returns
        -------
        Edges
            The edges, the geometry core's direction, without the geometry
            core's polygon id per edge.

        Notes
        -----
        16 B PER EDGE, NOT 20: nothing the route runs on an edge set reads
        the polygon ids (a route edge layer's ``poly_id`` counts its own
        rows, and ``Edges.from_rows`` never had them), so they are dropped
        as soon as the set is written. Measured on a design of 13.8 M flat
        contacts: 55 M edges, 1,050 MiB with them.
        """
        cdef unique_ptr[CEdgeSet] out = self._impl.get().to_edges(0)
        out.get().drop_polygon_ids()
        return Edges.wrap(move(out), self.layer_key)

    def clip_edges(self, Edges edges, str keep):
        """Edges cut at this MERGED region, the pieces ``keep`` names.

        Parameters
        ----------
        edges : Edges
            The edges to cut.
        keep : {"inside_part", "outside_part", "and", "not"}
            Which pieces stay: strictly inside; not strictly inside (on the
            outline or outside); inside or on; strictly outside
            (``bridge/edge_clip.hpp``).

        Returns
        -------
        Edges
            The kept pieces, each edge's in order from its start, under the
            edges' layer key.

        Raises
        ------
        ValueError
            For an unknown ``keep``.
        RuntimeError
            When the region has more rings, or a ring more edges, than one
            box index holds (``std::length_error``); the caller falls back.
        MemoryError
            When an allocation fails while the edges are cut
            (``std::bad_alloc``, carried out of the worker threads); nothing
            is left half-written, and the caller falls back.
        """
        cdef int code = _CLIP_KEEP.get(keep, -1)
        if code < 0:
            raise ValueError(f"clip_edges: keep is one of {sorted(_CLIP_KEEP)}, "
                             f"not {keep!r}")
        cdef CEdgeClipKeep mode = <CEdgeClipKeep>code
        cdef unique_ptr[CEdgeSet] out
        with nogil:
            out = clip_edges_to_region(edges._impl.get()[0],
                                       self._impl.get()[0], mode)
        return Edges.wrap(move(out), edges.layer_key)

    def kernel_edge_count(self):
        """Collect this region's edges as the distance kernels read them.

        Returns
        -------
        int
            The edge count. The rows themselves are released at once: this
            exists to measure the in-memory collection
            (``bridge::collect_kernel_edges``) against the geometry core's
            own :meth:`to_edges`, which the kernels no longer use.
        """
        cdef CKernelEdges edges
        with nogil:
            collect_kernel_edges(self._impl.get()[0], edges)
        return edges.count

    def kernel_edges(self, *, bint _native=False):
        """This region's edges exactly as the distance kernels read them.

        Returns
        -------
        rows : numpy.ndarray
            ``(edges, 4)`` -- x1, y1, x2, y2 in the region's own ring
            order, interior to the LEFT of each edge -- int32 when every
            coordinate fits it, else int64.
        polygon_ids : numpy.ndarray
            int32 polygon row per edge (a hole's edges carry its hull's).

        Notes
        -----
        One collection (``bridge::collect_kernel_edges``: polygon by
        polygon, zero-length edges dropped) and one copy into numpy:
        16 B per edge at int32 plus 4 B for its id. Written for a device
        path of the distance checks that took these rows into Python
        instead of re-deriving them from rings; the device lane
        (``src/kernel/checks/lane``) is now called from C++ with the edges
        the CPU kernels read, and nothing in the package calls this.
        """
        cdef CKernelEdges edges
        with nogil:
            collect_kernel_edges(self._impl.get()[0], edges)
        cdef int64_t n = edges.count
        cdef int32_t[::1] id_view
        cdef int32_t[:, ::1] narrow_view
        cdef int64_t[:, ::1] wide_view
        if _native:
            coords = (numpy_column_v1(None, take_result(edges.wide_rows)) if edges.wide else
                      pinned_column_v1(None, take_result(edges.narrow_rows)))
            return coords, pinned_column_v1(None, take_result(edges.polygon_ids))
        ids = np.empty(n, dtype=np.int32)
        rows = np.empty((n, 4), dtype=np.int64 if edges.wide else np.int32)
        if n == 0:
            return rows, ids
        id_view = ids
        memcpy(&id_view[0], edges.polygon_ids.data(), n * sizeof(int32_t))
        if edges.wide:
            wide_view = rows
            memcpy(&wide_view[0, 0], edges.wide_rows.data(), n * 4 * sizeof(int64_t))
        else:
            narrow_view = rows
            memcpy(&narrow_view[0, 0], edges.narrow_rows.data(), n * 4 * sizeof(int32_t))
        return rows, ids

    def distance_pairs(self, Region other, str subject_faces,
                       str partner_faces, str pool,
                       int64_t d, bint inclusive, bint different_polygons,
                       str metric, double angle_limit, str zero_distance,
                       int64_t min_projection, int64_t max_projection,
                       bint shielded, bint whole_edges, bint wide,
                       bint split_big_subjects=True, bint near_edge_pools=True,
                       int64_t team_min_candidates=8388608,
                       str net_match="any", subject_nets=None,
                       partner_nets=None, int64_t lane_budget=0,
                       unsigned int rect_modes=0, bint negative=False, *, bint _native=False):
        """A positive distance check of this region, as marker columns.

        Parameters
        ----------
        other : Region or None
            The intruder region of a two-layer check; None for a single-
            layer one (``pool`` "self" or "intra").
        subject_faces, partner_faces : {"material", "empty"}
            Across which side this region's edge and its partner's edge
            face each other: width is material / material, space empty /
            empty, enclosing material / empty, enclosed empty / material.
        pool : {"two_layer", "self", "intra"}
            Which edges a subject polygon is checked against: the other
            layer's, every polygon of this layer, or its own edges only.
        d : int
            The rule value in dbu, at least 0.
        inclusive : bool
            ``<=`` rather than ``<``: the value plus one dbu.
        different_polygons : bool
            Pair edges of two different polygons only.
        metric : {"euclidian", "square", "projection"}
        angle_limit : float
            Degrees; 90 is the default.
        zero_distance : str
            ``never``, ``touching``, ``collinear_touching``, ``overlapping``
            or ``always``.
        min_projection, max_projection : int
            The projection window in dbu, ``[min, max)``; ``max < 0`` is
            open.
        shielded : bool
            Run the shielding pass.
        whole_edges : bool
            Report whole edges rather than their near parts.
        wide : bool
            int64 columns (an int64 run), else int32.
        split_big_subjects, near_edge_pools : bool, optional
            How the work is spread, never the answer: a polygon with very
            many edges is run by a thread team, and a hollow polygon (a
            frame, a ring) gathers its pool near its edges. False
            reproduces the earlier schedule -- for measurement and for the
            tests that prove both give the same rows.
        team_min_candidates : int, optional
            The estimated pass-0 candidate visits from which a big polygon
            is worth a thread team; 0 forces the team (tests).
        net_match : {"any", "same", "different"}, optional
            The net constraint (``props_eq`` / ``props_ne``): a subject
            polygon meets only the polygons of its own net ("same") or of
            another net ("different") -- as partners and as shields; under
            "different" its intra-polygon pairs are dropped too, and in the
            "self" pool a pair is dropped only when a shield stands in both
            of its polygons' views (``checks::NetMatch``). Pools "self" and
            "two_layer" only.
        subject_nets, partner_nets : array-like of int64, optional
            Under a constraint, the net of every polygon row of this
            region and of ``other`` (a two-layer check); ignored otherwise.
        lane_budget : int, optional
            Device bytes a "self" pool check may use in the device lane
            (:func:`lane_configure`); 0, the default, runs the CPU kernels
            alone. Never the answer: the lane answers the subject polygons
            it can decide and the CPU kernels the rest, and the rows are
            the CPU kernels' rows as a set (their order may differ).

        Returns
        -------
        numpy.ndarray
            ``(8, rows)``: first edge x1 y1 x2 y2, second edge x1 y1 x2 y2
            per marker, interior to the RIGHT of each edge (the product's
            clockwise reading). The array owns the C++ block; nothing was
            copied after the kernels' own rows.

        Raises
        ------
        KeyError
            For a word that is not one of the above.
        ValueError
            For a distance the kernels refuse (not finite, past 2**61) or
            an angle limit outside [0, 180].

        Notes
        -----
        THE EDGES NEVER LEAVE C++: both regions' edges are collected in
        memory from the merged handles (``bridge::collect_kernel_edges``),
        handed to the kernels as spans, and released before the answer is
        written. The GIL is released for the whole call.
        """
        return self._distance_result(
            None, other, subject_faces, partner_faces, pool, d, inclusive, different_polygons,
            metric, angle_limit, zero_distance, min_projection, max_projection, shielded,
            whole_edges, wide, split_big_subjects, near_edge_pools, team_min_candidates,
            net_match, subject_nets, partner_nets, lane_budget, rect_modes, negative, _native)

    cdef object _distance_result(self, object owned_plan, Region other, str subject_faces,
                                 str partner_faces, str pool, int64_t d, bint inclusive,
                                 bint different_polygons, str metric, double angle_limit,
                                 str zero_distance, int64_t min_projection, int64_t max_projection,
                                 bint shielded, bint whole_edges, bint wide, bint split_big_subjects,
                                 bint near_edge_pools, int64_t team_min_candidates, str net_match,
                                 object subject_nets, object partner_nets, int64_t lane_budget,
                                 unsigned int rect_modes, bint negative, bint native=False):
        cdef CCheckOptions options
        cdef CPairColumns columns
        cdef vector[int64_t] mine_nets, their_nets
        cdef const vector[int64_t]* mine_ptr = NULL
        cdef const vector[int64_t]* their_ptr = NULL
        cdef CPolygonSet* intruder = NULL
        cdef CPolygonSet* subject = self._impl.get()
        cdef CCompareOp op = <CCompareOp>(1 if inclusive else 0)
        # through a C int: the codes are scoped enums, which Cython cannot
        # convert from a Python int itself
        options.subject_faces = <CFacingSide><int>_FACING[subject_faces]
        options.partner_faces = <CFacingSide><int>_FACING[partner_faces]
        options.pool = _POOLS[pool]
        options.rule_dbu = <double>d
        options.one_dbu = 1.0
        options.different_polygons = different_polygons
        options.metric = <CMetric><int>_METRICS[metric]
        options.angle_limit_deg = angle_limit
        options.zero_distance = <CZeroDistance><int>_ZERO_DISTANCE[zero_distance]
        options.min_proj_dbu = min_projection
        options.max_proj_dbu = max_projection
        options.with_shielding = shielded
        options.whole_edges = whole_edges
        options.rect_modes = rect_modes
        options.negative = negative
        options.return_source_ids = False
        options.different_properties = False
        options.net_match = <CNetMatch><int>_NET_MATCH[net_match]
        options.threads = 0
        options.debug = False
        options.split_big_subjects = split_big_subjects
        options.near_edge_pools = near_edge_pools
        options.team_min_candidates = team_min_candidates
        options.lane_budget_bytes = lane_budget
        if other is not None:
            intruder = other._impl.get()
        if (intruder == NULL) != (options.pool != 0):
            raise ValueError("distance_pairs: a two-layer pool needs the other "
                             "region, a single-layer pool none")
        if net_match != "any":
            _fill64(mine_nets, subject_nets)
            mine_ptr = &mine_nets
            if intruder != NULL:
                _fill64(their_nets, partner_nets)
                their_ptr = &their_nets
        with nogil:
            region_distance_pairs(subject[0], intruder, op, options, wide,
                                  columns, mine_ptr, their_ptr)
        if owned_plan is not None:
            return _lane_pair_owner(columns, wide, owned_plan.symmetric)
        if native:
            return _lane_pair_owner(columns, wide, options.pool != 0 and not negative)
        return _owned_columns(columns.release(), columns.rows(), wide)


# ---------------------------------------------------------------- hierarchy


def rect_filter_keep(first, wide, owner, layer, unsigned int modes,
                     rows=None, edge_frames=None, marker_frames=None, *, bint _native=False):
    """Filter borrowed scanner columns natively, with storage per marker.

    Parameters
    ----------
    first, wide : tuple
        Four host coordinate columns of markers and scanner edges.
    owner, layer : array-like
        Polygon identity and layer per scanner edge.
    modes : int
        Bitset in public rectangle mode order.
    rows, edge_frames, marker_frames : array-like, optional
        Source rows for whole edges, or frame keys for rounded pieces.

    Returns
    -------
    numpy.ndarray
        Boolean keep mask, one value per marker.
    """
    return _merge_rect_keep(first, wide, owner, layer, modes, rows, edge_frames, marker_frames, _native)
