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
"""Flatten build diagnostics, command context and process-local totals.

Only builders call start/finish; cache readers do nothing. Refusal strings
are kept per operand in the current command, admission verdicts weakly for
the read's lifetime. No geometry is exported for diagnostics.

THE COMMAND PROFILE (``DAVINCI_COMMAND_PROFILE=1``, a diagnostic switch read
once at import): every outermost routed command also emits one ``[CMD]``
line through the native run logger -- its name, wall seconds, the device
lane's counters it moved (calls, markers, net joins, relation calls) and the
process's memory around it (resident MiB before and after, the resident
high-water mark after) -- so a deck run's output, workers included, carries a
per-command time and memory profile that ``python -m testing.gpu_checks
profile`` aggregates. Off by default: nothing is timed.

THE DEEP RESOLVE (``_cppresolve.resolved``: a deep command's rows copied into
their groups' frames) emits a ``[FLAT]`` line too (:func:`finish_resolve`):
the stored rows in, the rows and points out, the halo, the contact pairs and
lattice rows it grouped on, its seconds and resident memory -- the one place
a hierarchical layer turns into placed copies without a region build.
"""

import contextlib
import contextvars
import functools
import os
import time

from davinci._kernel import (_FlatCommand, _FlatStatistics, _flat_clock, _flat_elapsed,
                             _flat_finish_region, _flat_host_bytes, _flat_region_bytes, _flat_rss_mib)

_ENABLED = os.environ.get("DAVINCI_FLAT_LOG", "1") != "0"
_PROFILE = os.environ.get("DAVINCI_COMMAND_PROFILE", "0") not in ("", "0")
_CURRENT = contextvars.ContextVar("flat_command", default=None)
_STATISTICS = _FlatStatistics()
#: The lane counters a ``[CMD]`` line reports the growth of, with the name it prints.
_PROFILED_COUNTERS = (("calls", "lane_calls"), ("device_markers", "lane_markers"), ("net_joins", "net_joins"),
                      ("relation_calls", "relation_calls"), ("merge_cluster_calls", "merge_clusters"),
                      ("declined", "lane_declined"))


def _slot(layer, name, default=None):
    """Read metadata without invoking a hollow layer's materialisation.

    Returns
    -------
    object
        The slot, or its default.
    """
    try:
        return object.__getattribute__(layer, name)
    except AttributeError:
        return default


def _base(layer):
    """Canonical identity shared by a read and its hierarchical views.

    Returns
    -------
    Layer
        The product read, or the operand itself for derived geometry.
    """
    base = _slot(layer, "_hbase")
    if base is not None:
        return base
    source = _slot(layer, "_source")
    return layer if source is None else source


@contextlib.contextmanager
def command(name, receiver):
    """Keep the outer command's name and operand-specific refusal strings.

    Parameters
    ----------
    name : str
        Public command name.
    receiver : Layer
        The command's receiver, for helpers without a layer argument.
    """
    if not _ENABLED or _CURRENT.get() is not None:
        yield
        return
    token = _CURRENT.set(_FlatCommand(name, receiver))
    try:
        yield
    finally:
        _CURRENT.reset(token)


def routed_command(name, method):
    """Wrap both plain-layer dispatch and direct route-method calls.

    Returns
    -------
    callable
        The method, with a context restored even when it raises.
    """
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        """Run one public command with flatten attribution.

        Returns
        -------
        object
            The command's result.
        """
        if _PROFILE and _CURRENT.get() is None:
            return _profiled(name, method, self, args, kwargs)
        with command(name, self):
            return method(self, *args, **kwargs)
    return call


def _profiled(name, method, receiver, args, kwargs):
    """Run one outermost command, then log its wall seconds and the lane's share of it.

    Parameters
    ----------
    name : str
        Public command name.
    method : callable
        The command's route method.
    receiver : Layer
        Its receiver.
    args, kwargs : tuple, dict
        Its arguments.

    Returns
    -------
    object
        The command's result.

    Notes
    -----
    The ``[CMD]`` line is written even when the command raises, with the
    time it took to fail. Nested commands (a command's own calls) are
    attributed to the outermost one, as the flatten diagnostics are.
    """
    from davinci._kernel import lane_counters

    before = lane_counters()
    rss_before = _rss_mib()
    began = time.perf_counter()
    try:
        with command(name, receiver):
            return method(receiver, *args, **kwargs)
    finally:
        elapsed = time.perf_counter() - began
        after = lane_counters()
        moved = " ".join(f"{label}={after[key] - before[key]}" for key, label in _PROFILED_COUNTERS)
        # the lane's start-up this command paid (its context and program, once per process that
        # opens the device): what a deck's fresh worker per table pays again
        startup = after["build_seconds"] - before["build_seconds"]
        # the process's memory around the command: resident before and after, and the resident
        # high-water mark after it (the peak any command so far reached; a jump names the command
        # that set it) -- a deck run's memory profile per command, workers included
        log(f"[CMD] cmd={name} seconds={elapsed:.6f} {moved} lane_startup={startup:.6f} "
            f"rss_mib={rss_before:.3f}->{_rss_mib():.3f} hwm_mib={_hwm_mib():.3f} pid={os.getpid()}")


def note(layer, reason, remember=False):
    """Record a refusal where decided, optionally for a read's lifetime.

    Parameters
    ----------
    layer : Layer or None
        Refused operand; None uses the current receiver.
    reason : str
        Refusal key or admission verdict.
    remember : bool
        Persist an admission verdict through cached audit lookups.
    """
    if not _ENABLED:
        return
    current = _CURRENT.get()
    if layer is None:
        layer = None if current is None else current.receiver
    if layer is None:
        return
    _STATISTICS.note(current, _base(layer), reason, remember)


def reason_for(layer):
    """Most recent refusal for this operand in this call, then admission.

    Returns
    -------
    str
        A reason, or unknown when the caller never decided one.
    """
    base = _base(layer)
    return _STATISTICS.reason(_CURRENT.get(), base)


def _rss_mib():
    """Read resident pages once, without walking mappings.

    Returns
    -------
    float
        Resident MiB, or -1 when procfs is unavailable.
    """
    return _flat_rss_mib()


def _hwm_mib():
    """Read the process's resident high-water mark (``VmHWM``), once.

    Returns
    -------
    float
        Peak resident MiB so far, or -1 when procfs does not say.
    """
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:  # loop-ok: a few dozen lines, once per profiled command
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return -1.0


def start(layer, why=None, stored_rows=None, cells=None, force_reason=False):
    """Begin measuring an actual build, never a cache lookup.

    Returns
    -------
    tuple or None
        Identity, counts, reason, start RSS and clock; None when silent.
    """
    if not _ENABLED:
        return None
    base = _base(layer)
    sizes = _slot(base, "_sizes")
    table = _slot(base, "_ctable")
    if sizes is None and table is not None:
        sizes = table["sizes"]
    if stored_rows is None:
        stored_rows = 0 if sizes is None else int(sizes.shape[0])
    if cells is None:
        cells = int(getattr(_slot(base, "_layout"), "cell_count", 0))
    identity = f"{_slot(layer, '_layer', '?')}/{_slot(layer, '_datatype', '?')}"
    return _STATISTICS.start(identity, _CURRENT.get(), reason_for(layer), why, force_reason,
                             stored_rows, cells, _rss_mib, _flat_clock)


def totals():
    """Flatten event totals for this process, excluding inherited events.

    Returns
    -------
    tuple
        Event count, estimated retained bytes and build wall seconds.
    """
    return _STATISTICS.totals()


def _finish(ticket, rows, points, size, elapsed, after):
    """Emit a measured build through the native run logger.

    Parameters
    ----------
    ticket : tuple
        The start record.
    rows, points, size : int
        Flat polygons, vertices (including holes) and estimated bytes.
    """
    _STATISTICS.record(size, elapsed)
    layer, name, why, stored, cells, before, _ = ticket
    log(f"[FLAT] layer={layer} cmd={name} why={why} stored_rows={stored} cells={cells} "
        f"flat_rows={rows} flat_points={points} bytes={size} seconds={elapsed:.6f} "
        f"rss_mib={before:.3f}->{after:.3f} pid={os.getpid()}")


def finish(ticket, region):
    """Measure the resulting region without exporting its geometry.

    Parameters
    ----------
    ticket : tuple or None
        The start record; None disables all measurements.
    region : Region
        The newly built merged region.
    """
    if ticket is not None:
        elapsed, after = _flat_elapsed(_flat_clock, ticket), _rss_mib()
        if _flat_finish_region(region, ticket, elapsed, after, _finish):
            return
        counts = region.build_counts()
        rows, points = counts if counts is not None else (int(region.count()), int(region.vertex_count()))
        _finish(ticket, rows, points, _flat_region_bytes(rows, points), elapsed, after)


def finish_resolve(ticket, answer, pairs, width, halo):
    """Measure a deep resolve: the rows copied into their groups' frames.

    Parameters
    ----------
    ticket : tuple or None
        The start record; None disables all measurements.
    answer : tuple
        ``(x, y, sizes, frame, pid)`` as ``_cppresolve.resolved`` answers.
    pairs : tuple
        ``(first, second, lattice)``: the halo map it grouped on.
    width : int
        Bytes per output coordinate.
    halo : int
        The halo in dbu.

    Notes
    -----
    The line is the ``[FLAT]`` line of a build with the resolve's facts
    after the memory: ``resolve_halo``, ``resolve_pairs`` (stored-row pairs
    in contact somewhere in the projection) and ``resolve_lattice`` (array
    rows raising a group's frame). ``flat_rows`` / ``flat_points`` count the
    answer's copies -- rows that stayed in their own cell's frame included,
    so the ratio to ``stored_rows`` is the expansion the resolve made. A
    resolve that made no copy (every row answered in its own cell, or one
    placed copy each) is silent: nothing of it is flat. The line is not an
    event of :func:`totals`, which count region and host-view builds.
    """
    if ticket is None or int(len(answer[2])) <= int(ticket[3]):
        return                                       # no copies made: nothing left its cell
    elapsed, after = _flat_elapsed(_flat_clock, ticket), _rss_mib()
    rows, points = int(len(answer[2])), int(len(answer[0]))
    size = _flat_host_bytes(points * int(width), points * int(width), rows * 8)
    lattice = pairs[2]
    lattice_rows = int(lattice.shape[0]) if getattr(lattice, "ndim", 1) == 2 else int(len(lattice)) // 3
    # not recorded in the process totals: those count region and host-view BUILDS (a deep answer
    # that stays in its frames adds no build, which the deep merge's tests hold it to)
    layer, name, why, stored, cells, before, _ = ticket
    log(f"[FLAT] layer={layer} cmd={name} why={why} stored_rows={stored} cells={cells} "
        f"flat_rows={rows} flat_points={points} bytes={size} seconds={elapsed:.6f} "
        f"rss_mib={before:.3f}->{after:.3f} resolve_halo={int(halo)} resolve_pairs={int(len(pairs[0]))} "
        f"resolve_lattice={lattice_rows} pid={os.getpid()}")


def finish_host(ticket, layer):
    """Measure an already-built host projection from its column metadata.

    Parameters
    ----------
    ticket : tuple or None
        The start record.
    layer : Layer
        The newly flattened polygon owner.
    """
    if ticket is not None:
        elapsed, after = _flat_elapsed(_flat_clock, ticket), _rss_mib()
        x, y, sizes = layer.x, layer.y, layer.sizes
        size = _flat_host_bytes(int(x.nbytes), int(y.nbytes), int(sizes.nbytes))
        _finish(ticket, int(sizes.shape[0]), int(x.shape[0]), size, elapsed, after)


def log(message):
    """Write to the same stderr logger as the native layer TOTAL lines.

    Parameters
    ----------
    message : str
        One diagnostic line.
    """
    from davinci._core import log_message

    log_message(message)


def wrap_classes(classes):
    """Attribute direct calls before a hierarchical override reads its part.

    Parameters
    ----------
    classes : tuple of type
        Route classes whose public command overrides need context.
    """
    from davinci._cppops import ROUTED_COMMANDS

    for cls in classes:  # loop-ok: route classes
        for name in ROUTED_COMMANDS:  # loop-ok: command names
            if name in vars(cls):
                setattr(cls, name, routed_command(name, vars(cls)[name]))
