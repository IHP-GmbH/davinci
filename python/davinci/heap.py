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
"""Freed heap handed back to the system after the commands that freed a lot.

WHY. glibc keeps what a command frees in its arenas, so a deck run's
footprint only ever climbs to its largest transient and stays there:
on the Cascode LNA the rules phase sat at 630-822 MB where the live data
was ~320 MB, and every rule's "left" memory went to zero once
``malloc_trim(0)`` ran (measured 2026-10-20). Every later level sits on
top of that retained heap.

WHERE IT PAYS. Not per small op and not by a global allocator setting:
mmap and trim thresholds of 128 KiB cut the same run's peak by a tenth
and made it 4.6x slower, because every allocation then went to the
kernel. A trim is not free either -- measured on the server
(2026-10-20, a probe that timed the trim alone): it
walks every free chunk, 130-160 ms on a heap of ~10^5 free chunks even
when nothing can be returned, and growing back into returned memory
costs page faults, ~0.9 ms per MB on the loaded server. So the
allocator is asked only at the END of a top-level command that ran for
at least :data:`_MIN_COMMAND_S`, and only when the process's resident
size has grown by :data:`_TRIM_FLOOR` since the last trim -- one read of
``/proc/self/statm`` decides it. Asking glibc how much it holds free
(``mallinfo2``) would walk the same chunks: 18 ms on that heap.

``flatten_rows`` is the exception: it trims after every flatten
(``floor=0``), as before this module -- what a flatten frees is a large
contiguous transient, the trim costs well under 1 ms there, and waiting
for the floor kept the rules phase's average footprint higher.

WHAT IT MISSES, knowingly: a command that frees live data while the
heap it leaves stays resident does not grow the RSS, so it is not
trimmed; the footprint is then no larger than it already was.
"""
from __future__ import annotations

import logging
import os
from time import perf_counter

_LOG = logging.getLogger("davinci.heap")

#: Resident growth since the last trim before another one is worth it:
#: the trim's own walk plus the page faults of growing back into what it
#: returns (~0.25 s for 256 MiB on the loaded server) stay a small share
#: of the commands that produced that much.
_TRIM_FLOOR = 256 << 20

#: Seconds a command must run before its freed heap is even looked at.
#: Writing the floor's worth of memory takes longer than this, so a
#: shorter command has nothing worth returning.
_MIN_COMMAND_S = 0.02

_PAGE = os.sysconf("SC_PAGE_SIZE")

#: Resident bytes right after the last trim, lowered whenever the
#: process shrinks: growth is measured from here.
_BASELINE = 0

#: The allocator's trim, bound on first use: ``davinci._core`` is a
#: compiled module the package imports after this one.
_TRIM = None

#: Trims done, resident bytes they handed back, and seconds they took --
#: read by :func:`trim_stats`.
_STATS = {"trims": 0, "released": 0, "seconds": 0.0}


def _resident_bytes():
    """Return this process's resident size.

    Returns
    -------
    int
        Bytes, from ``/proc/self/statm``; 0 where procfs cannot answer,
        which keeps every trim off.
    """
    try:
        with open("/proc/self/statm", "rb") as handle:
            return int(handle.read().split()[1]) * _PAGE
    except (OSError, IndexError, ValueError):
        return 0


def resident_bytes():
    """Return this process's resident size (one ``/proc/self/statm`` read).

    Returns
    -------
    int
        Bytes; 0 where procfs cannot answer.
    """
    return _resident_bytes()


def _trim():
    """Run ``malloc_trim(0)`` through the engine's binding.

    Returns
    -------
    bool
        Whether the allocator returned anything.
    """
    global _TRIM
    if _TRIM is None:
        from davinci._core import trim_memory
        _TRIM = trim_memory
    return _TRIM()


def release_freed_heap(floor=None):
    """Trim the heap when the process has grown by ``floor`` since the last.

    Parameters
    ----------
    floor : int, optional
        Resident growth that makes a trim worth it; :data:`_TRIM_FLOOR`
        when omitted.

    Returns
    -------
    int
        Resident bytes the trim handed back (0 when none was due).
    """
    global _BASELINE
    resident = _resident_bytes()
    _BASELINE = min(_BASELINE, resident)
    if resident - _BASELINE < (_TRIM_FLOOR if floor is None else floor):
        return 0
    started = perf_counter()
    _trim()
    elapsed = perf_counter() - started
    _BASELINE = _resident_bytes()
    released = max(0, resident - _BASELINE)
    _STATS["trims"] += 1
    _STATS["released"] += released
    _STATS["seconds"] += elapsed
    _LOG.debug("heap trim: %d MiB resident, %d MiB released in %.1f ms",
               resident >> 20, released >> 20, elapsed * 1e3)
    return released


def after_command(started):
    """Return a long command's freed heap, if the process grew a lot.

    Parameters
    ----------
    started : float
        ``time.perf_counter()`` when the command began.

    Returns
    -------
    int
        Bytes handed back (0 for a short command or a small growth).
    """
    if perf_counter() - started < _MIN_COMMAND_S:
        return 0
    return release_freed_heap()


def trim_stats():
    """Return what the trims of this process did so far.

    Returns
    -------
    dict
        ``trims`` (count), ``released`` (resident bytes) and ``seconds``.
    """
    return dict(_STATS)


__all__ = ["after_command", "release_freed_heap", "resident_bytes",
           "trim_stats"]
