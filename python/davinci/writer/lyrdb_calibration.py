# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""Adaptive thread calibration for the native LYRDB formatter.

The formatter and destination storage are deliberately measured apart.  The
formatter probe calls the native item formatter at candidate OpenMP widths;
the storage probe makes one bounded write beside the destination and forces
it durable.  Selection then uses the smallest width within five percent of
the best predicted end-to-end rate.
"""
from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import platform
import stat
import sys
import tempfile
import time

_CACHE_ABI = 1
_PROBE_BYTES = 8 << 20
_LOW_SPACE_RESERVE = 64 << 20
_TOLERANCE_PERCENT = 5
_CACHE = {}
_CACHE_FILES = set()


def process_cpu_availability() -> int:
    """Return the CPUs this process can actually use.

    Returns
    -------
    int
        The smallest positive process, affinity, and host CPU count.
    """
    from davinci._kernel import facade_calibration_availability

    counts = [os.cpu_count() or 1]
    process_count = getattr(os, "process_cpu_count", None)
    if process_count is not None:
        counts.append(process_count() or 1)
    if hasattr(os, "sched_getaffinity"):
        counts.append(len(os.sched_getaffinity(0)) or 1)
    return facade_calibration_availability(counts)


def candidate_widths(cap: int) -> tuple[int, ...]:
    """Build power-of-two candidates plus the exact cap.

    Parameters
    ----------
    cap : int
        Positive hard upper bound.

    Returns
    -------
    tuple of int
        Ascending candidate widths, always including one and ``cap``.
    """
    if cap < 1:
        raise ValueError("LYRDB thread cap must be positive")
    from davinci._kernel import facade_calibration_widths

    return facade_calibration_widths(cap)


def balanced_orders(widths: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Return repeated forward/reverse measurement orders.

    Parameters
    ----------
    widths : tuple of int
        Candidate widths.

    Returns
    -------
    tuple of tuple
        Four passes; every position bias is paired with its reverse.
    """
    from davinci._kernel import facade_calibration_orders

    return facade_calibration_orders(widths)


def _median_int(values: list[int]) -> int:
    """Return the integer midpoint of a timing sample.

    Parameters
    ----------
    values : list of int
        Non-empty nanosecond samples.

    Returns
    -------
    int
        The middle value, or the integer midpoint of the middle pair.
    """
    from davinci._kernel import facade_calibration_median

    return facade_calibration_median(values)


def _parent_device(path: str) -> tuple[str, int]:
    """Resolve the destination parent and device.

    Parameters
    ----------
    path : str
        Final report path.

    Returns
    -------
    tuple
        Absolute parent path and its device id.
    """
    parent = os.path.dirname(os.path.abspath(path)) or os.curdir
    return parent, int(os.stat(parent).st_dev)


def _file_identity(path: str) -> tuple[int, int, int, int]:
    """Return a rebuild-sensitive installed-file identity.

    Parameters
    ----------
    path : str
        Installed module path.

    Returns
    -------
    tuple
        Device, inode, byte size, and nanosecond modification time -- the
        file itself, whatever path reached it, from one stat. Resolving the
        real path instead walked every directory above the file.
    """
    info = os.stat(path)
    return (int(info.st_dev), int(info.st_ino), int(info.st_size),
            int(info.st_mtime_ns))


def calibration_cache_key(path: str, user_cap: int,
                          runtime_cap: int) -> tuple:
    """Build the machine/build/runtime/destination cache identity.

    Parameters
    ----------
    path : str
        Final report path.
    user_cap, runtime_cap : int
        User and current OpenMP caps.

    Returns
    -------
    tuple
        A key invalidated by machine, build, runtime, cap, or device.
    """
    from davinci import _core
    _, device = _parent_device(path)
    affinity = tuple(sorted(os.sched_getaffinity(0))) \
        if hasattr(os, "sched_getaffinity") else ()
    build = (_file_identity(_core.__file__), _file_identity(__file__))
    runtime = (sys.version_info[:3], int(runtime_cap))
    machine = (platform.machine(), platform.node(), affinity,
               process_cpu_availability())
    return (_CACHE_ABI, machine, build, runtime, device, int(user_cap))


def _cache_path(key: tuple) -> tuple[str, str]:
    """Resolve the private persistent cache path.

    Parameters
    ----------
    key : tuple
        Complete safe invalidation identity.

    Returns
    -------
    tuple of str
        Cache path and its SHA-256 key.
    """
    digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()
    uid = os.getuid() if hasattr(os, "getuid") else 0
    name = f"davinci-lyrdb-calibration-{uid}-{digest}.json"
    return os.path.join(tempfile.gettempdir(), name), digest


def _read_cache(key: tuple) -> dict | None:
    """Read and validate one private cache record.

    Parameters
    ----------
    key : tuple
        Complete safe invalidation identity.

    Returns
    -------
    dict or None
        Valid decision, or no decision on any unsafe/stale record.
    """
    path, digest = _cache_path(key)
    try:
        info = os.lstat(path)
        owner_ok = not hasattr(os, "getuid") or info.st_uid == os.getuid()
        if not stat.S_ISREG(info.st_mode) or not owner_ok or info.st_mode & 0o077:
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(path, flags), encoding="utf-8") as handle:
            result = json.load(handle)
        if result.pop("_key", None) != digest:
            return None
        width, cap = int(result["threads"]), int(result["cap"])
        if width < 1 or width > cap:
            return None
        _CACHE_FILES.add(path)
        return result
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def _write_cache(key: tuple, result: dict) -> None:
    """Atomically persist one private cache record.

    Parameters
    ----------
    key : tuple
        Complete safe invalidation identity.
    result : dict
        Valid calibration decision.
    """
    path, digest = _cache_path(key)
    fd = -1
    temporary = ""
    try:
        fd, temporary = tempfile.mkstemp(
            prefix=".davinci-lyrdb-cache-", dir=os.path.dirname(path))
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            json.dump(dict(result, _key=digest), handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = ""
        _CACHE_FILES.add(path)
    except (OSError, TypeError, ValueError):
        pass
    finally:
        if fd >= 0:
            os.close(fd)
        if temporary:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def _cached(key: tuple) -> dict | None:
    """Look up a process or persistent decision.

    Parameters
    ----------
    key : tuple
        Complete safe invalidation identity.

    Returns
    -------
    dict or None
        Valid cached result, if one exists.
    """
    result = _CACHE.get(key)
    if result is None:
        result = _read_cache(key)
        if result is not None:
            _CACHE[key] = result
    return result


def _free_bytes(parent: str) -> int:
    """Read destination bytes available to this user.

    Parameters
    ----------
    parent : str
        Destination directory.

    Returns
    -------
    int
        Available bytes, honoring filesystem reservation.
    """
    stats = os.statvfs(parent)
    return int(stats.f_bavail) * int(stats.f_frsize)


def _write_probe(fd: int, byte_count: int) -> tuple[int, int]:
    """Bulk-write deterministic bytes and force durability.

    Parameters
    ----------
    fd : int
        Open probe-file descriptor.
    byte_count : int
        Exact bounded byte count.

    Returns
    -------
    tuple of int
        Bulk-write and ``fdatasync`` nanoseconds, separately.
    """
    from davinci._kernel import facade_write_probe

    write_ns = facade_write_probe(fd, byte_count, 1 << 20)
    written = time.monotonic_ns()
    os.fdatasync(fd)
    return write_ns, time.monotonic_ns() - written


def measure_destination(path: str, byte_count: int = _PROBE_BYTES,
                        reserve: int = _LOW_SPACE_RESERVE) -> dict:
    """Measure bounded same-filesystem bulk write and durability.

    Parameters
    ----------
    path : str
        Final report path; the probe is created beside it.
    byte_count, reserve : int, optional
        Probe size and free-space floor.

    Returns
    -------
    dict
        Integer timings/rates and a reason on safe fallback.
    """
    from davinci._kernel import (facade_calibration_required,
                                 facade_calibration_rate)

    parent, device = _parent_device(path)
    needed = facade_calibration_required(byte_count, reserve)
    if byte_count < 1 or _free_bytes(parent) < needed:
        return {"ok": False, "reason": "low_space", "device": device}
    fd = -1
    probe = ""
    try:
        fd, probe = tempfile.mkstemp(prefix=".davinci-lyrdb-probe-",
                                     dir=parent)
        write_ns, sync_ns = _write_probe(fd, byte_count)
        rate = facade_calibration_rate(byte_count, write_ns, sync_ns)
        return {"ok": True, "bytes": byte_count, "write_ns": write_ns,
                "sync_ns": sync_ns, "durable_bytes_s": rate,
                "device": device}
    except OSError as exc:
        return {"ok": False, "reason": f"io_error:{exc.errno}",
                "device": device}
    finally:
        if fd >= 0:
            os.close(fd)
        if probe:
            try:
                os.unlink(probe)
            except FileNotFoundError:
                pass


def measure_formatter(widths: tuple[int, ...], items: int) -> dict:
    """Measure the native formatter in balanced repeated orders.

    Parameters
    ----------
    widths : tuple of int
        Candidate OpenMP widths.
    items : int
        Items per bounded sample.

    Returns
    -------
    dict
        Exact byte count plus every timing and per-width median.
    """
    from davinci._core import lyrdb_format_probe
    from davinci._kernel import facade_calibration_measure

    return facade_calibration_measure(widths, items, lyrdb_format_probe)


def select_width(format_result: dict, storage_result: dict,
                 tolerance: int = _TOLERANCE_PERCENT) -> int:
    """Choose the smallest near-best end-to-end width.

    Parameters
    ----------
    format_result, storage_result : dict
        Separated calibration measurements.
    tolerance : int, optional
        Allowed percentage behind the best predicted end-to-end rate.

    Returns
    -------
    int
        Smallest qualifying candidate width.
    """
    from davinci._kernel import facade_calibration_select

    return facade_calibration_select(format_result, storage_result, tolerance)


def calibrate(path: str, threads: int, runtime_cap: int,
              items: int = 32768) -> dict:
    """Calibrate or retrieve the adaptive LYRDB formatter width.

    Parameters
    ----------
    path : str
        Final report path.
    threads : int
        User cap; zero means the process/runtime availability.
    runtime_cap : int
        Current OpenMP maximum from the native runtime.
    items : int, optional
        Bounded native formatter sample size.

    Returns
    -------
    dict
        Selected width, cap, provenance, measurements, and cache state.
    """
    if threads < 0:
        raise ValueError("report threads must be zero or a positive integer")
    from davinci._kernel import facade_calibration_cap

    available = process_cpu_availability()
    cap = facade_calibration_cap(available, threads, int(runtime_cap))
    key = calibration_cache_key(path, threads, runtime_cap)
    cached = _cached(key)
    if cached is not None:
        return dict(cached, cache_hit=True)
    widths = candidate_widths(cap)
    storage = measure_destination(path)
    formatted = measure_formatter(widths, items)
    chosen = select_width(formatted, storage)
    result = {"threads": chosen, "cap": cap, "available": available,
              "user_cap": threads, "runtime_cap": int(runtime_cap),
              "cache_hit": False, "cache_scope": "persistent",
              "storage": storage,
              "formatter": formatted,
              "tolerance_percent": _TOLERANCE_PERCENT}
    _CACHE[key] = result
    _write_cache(key, result)
    logging.getLogger("davinci").info(
        "report: calibrated LYRDB formatter at %d threads (cap %d, "
        "destination probe %s)", chosen, cap,
        "ok" if storage.get("ok") else storage.get("reason"))
    return result


def clear_cache() -> None:
    """Clear the process calibration cache.

    Notes
    -----
    This is a unit-test and diagnostics aid; normal reports retain decisions.
    """
    uid = os.getuid() if hasattr(os, "getuid") else 0
    prefix = f"davinci-lyrdb-calibration-{uid}-"
    _CACHE.clear()
    paths = set(_CACHE_FILES)
    pattern = os.path.join(tempfile.gettempdir(), prefix + "*.json")
    paths.update(glob.glob(pattern))
    for path in paths:  # loop-ok: files
        try:
            os.unlink(path)
        except OSError:
            pass
    _CACHE_FILES.clear()
