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
"""The host's resources as the run sees them: the thread pool and free memory.

WHAT IS HERE. :func:`run_setup` (``davinci.run_setup``), the run-wide
resource decision a host application can read: the device, the OpenMP
pool the C++ kernels share, the user's ceilings and what the machine
offers. :func:`resolve_threads` reads the compiled run context through
its settings interface. :func:`host_free_bytes` reads the memory free to
this process, the machine's and its cgroup's.
"""
from __future__ import annotations

import logging
import os

__all__ = ["BUDGET_RESERVE", "host_free_bytes", "resolve_threads", "run_setup"]

_LOG = logging.getLogger("davinci")

#: A memory budget's reserve factor: a slab is sized to a share of the free
#: memory, never all of it (the nets' and the deep resolve's batches).
BUDGET_RESERVE = 2

_RUN_SETUP_LOGGED = False


def resolve_threads():
    """Read the OpenMP team chosen by the compiled run context.

    Returns
    -------
    int
        The pool size now in effect.

    Notes
    -----
    Explicit ``settings.threads`` wins; ``settings.max_threads`` caps the
    result. Otherwise C++ adopts the host application's original team,
    or leaves a service reserve and one third of the idle CPU budget free.
    The budget uses this process's affinity and cgroup CPU quota. The
    observation is cached and shared by API commands and deck runs.
    """
    from davinci._runcontext import resolve_threads as native_threads

    threads = native_threads()
    _log_run_setup(threads)
    return threads


def _setup_snapshot(threads):
    """The public setup dictionary.

    Parameters
    ----------
    threads : int
        Resolved process-wide pool size.

    Returns
    -------
    dict
        Device, pool, user ceilings and the machine's cores.
    """
    from davinci import _kernel
    from davinci.settings import settings

    device = "cpu" if settings.device == "auto" else settings.device
    return {"device": device, "threads": threads,
            "max_threads": settings.max_threads,
            "max_memory_gb": settings.max_memory_gb,
            **_kernel.run_context_resources()}


def _log_run_setup(threads):
    """Log the setup once per process, at info level.

    Parameters
    ----------
    threads : int
        Resolved process-wide pool size.
    """
    global _RUN_SETUP_LOGGED
    if _RUN_SETUP_LOGGED:
        return
    _LOG.info("run setup: %s", _setup_snapshot(threads))
    _RUN_SETUP_LOGGED = True


def run_setup():
    """Return the run-wide resource decision.

    Returns
    -------
    dict
        ``device``, ``threads`` (the pool :func:`resolve_threads` sized),
        ``max_threads``, ``max_memory_gb``, ``machine_cores``,
        ``usable_cores``, ``idle_cores`` and ``reserve_cores``.
    """
    threads = resolve_threads()
    return dict(_setup_snapshot(threads))


def host_free_bytes():
    """Host memory free to this process: the machine's, and its cgroup's.

    Returns
    -------
    int
        The smaller of the host's available pages and the cgroup
        allowance (``memory.max - memory.current``); the host's alone
        where there is no cgroup v2 box.
    """
    free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    try:
        with open("/proc/self/cgroup") as fh:
            path = fh.read().rsplit(":", 1)[-1].strip()
        base = "/sys/fs/cgroup" + path
        with open(base + "/memory.max") as fh:
            ceiling = fh.read().strip()
        if ceiling != "max":
            with open(base + "/memory.current") as fh:
                current = int(fh.read().strip())
            free = min(free, max(0, int(ceiling) - current))
    except OSError:
        pass
    return free
