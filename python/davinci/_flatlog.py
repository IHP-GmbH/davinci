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
"""

import contextlib
import contextvars
import functools
import os
import time
import weakref

_ENABLED = os.environ.get("DAVINCI_FLAT_LOG", "1") != "0"
_CURRENT = contextvars.ContextVar("flat_command", default=None)
_READ_REASONS = {}
_TOTALS = [os.getpid(), 0, 0, 0.0]
_PAGE_MIB = os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)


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
    token = _CURRENT.set((name, receiver, {}))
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
        with command(name, self):
            return method(self, *args, **kwargs)
    return call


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
        layer = None if current is None else current[1]
    if layer is None:
        return
    base = _base(layer)
    key = id(base)
    if current is not None:
        current[2][key] = reason
    if remember:
        def forget(ref):
            """Release the string with its read, including recycled ids.

            Parameters
            ----------
            ref : weakref.ref
                The dead read's reference.
            """
            if _READ_REASONS.get(key, (None,))[0] is ref:
                del _READ_REASONS[key]
        _READ_REASONS[key] = (weakref.ref(base, forget), reason)


def reason_for(layer):
    """Most recent refusal for this operand in this call, then admission.

    Returns
    -------
    str
        A reason, or unknown when the caller never decided one.
    """
    base = _base(layer)
    key = id(base)
    current = _CURRENT.get()
    if current is not None and key in current[2]:
        return current[2][key]
    entry = _READ_REASONS.get(key)
    return entry[1] if entry is not None and entry[0]() is base else "unknown"


def _rss_mib():
    """Read resident pages once, without walking mappings.

    Returns
    -------
    float
        Resident MiB, or -1 when procfs is unavailable.
    """
    try:
        with open("/proc/self/statm", encoding="ascii") as handle:
            return int(handle.read().split()[1]) * _PAGE_MIB
    except (OSError, ValueError, IndexError):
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
    current = _CURRENT.get()
    name = "unknown" if current is None else current[0]
    reason = reason_for(layer)
    if force_reason or reason == "unknown":
        reason = why or "unknown"
    return (identity, name, reason, stored_rows, cells,
            _rss_mib(), time.perf_counter())


def totals():
    """Flatten event totals for this process, excluding inherited events.

    Returns
    -------
    tuple
        Event count, estimated retained bytes and build wall seconds.
    """
    if _TOTALS[0] != os.getpid():
        _TOTALS[:] = [os.getpid(), 0, 0, 0.0]
    return tuple(_TOTALS[1:])


def _finish(ticket, rows, points, size, elapsed, after):
    """Emit a measured build through the native run logger.

    Parameters
    ----------
    ticket : tuple
        The start record.
    rows, points, size : int
        Flat polygons, vertices (including holes) and estimated bytes.
    """
    totals()
    _TOTALS[1] += 1
    _TOTALS[2] += size
    _TOTALS[3] += elapsed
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
        elapsed, after = time.perf_counter() - ticket[6], _rss_mib()
        counts = region.build_counts()
        rows, points = counts if counts is not None else (int(region.count()), int(region.vertex_count()))
        _finish(ticket, rows, points, 16 * points + 64 * rows, elapsed, after)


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
        elapsed, after = time.perf_counter() - ticket[6], _rss_mib()
        x, y, sizes = layer.x, layer.y, layer.sizes
        size = sum(int(c.nbytes) for c in (x, y, sizes))  # loop-ok: three columns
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
