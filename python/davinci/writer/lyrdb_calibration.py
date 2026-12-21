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

_CACHE_ABI = 1
_PROBE_BYTES = 8 << 20
_LOW_SPACE_RESERVE = 64 << 20
_TOLERANCE_PERCENT = 5


def process_cpu_availability() -> int:
    """Return the CPUs this process can actually use.

    Returns
    -------
    int
        The smallest positive process, affinity, and host CPU count.
    """
    from davinci._kernel import _sp11_availability

    return _sp11_availability()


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
    from davinci._kernel import _sp10_parent_device

    return _sp10_parent_device(path)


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
    from davinci._kernel import _sp10_file_identity

    return _sp10_file_identity(path)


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
    from davinci._kernel import _sp10_cache_key

    return _sp10_cache_key(path, user_cap, runtime_cap, __file__)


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
    from davinci._kernel import _sp10_cache_path

    return _sp10_cache_path(key)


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
    from davinci._kernel import _sp10_lookup

    return _sp10_lookup(key, True)


def _write_cache(key: tuple, result: dict) -> None:
    """Atomically persist one private cache record.

    Parameters
    ----------
    key : tuple
        Complete safe invalidation identity.
    result : dict
        Valid calibration decision.
    """
    from davinci._kernel import _sp10_write_record

    return _sp10_write_record(key, result)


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
    from davinci._kernel import _sp10_lookup

    return _sp10_lookup(key, False)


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
    from davinci._kernel import _sp11_free_bytes

    return _sp11_free_bytes(parent)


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
    from davinci._kernel import _sp11_write_probe

    return _sp11_write_probe(fd, byte_count, 1 << 20)


def measure_destination(path: str, byte_count: int = _PROBE_BYTES,
                        reserve: int = _LOW_SPACE_RESERVE, *, _sync=None) -> dict:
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
    from davinci._kernel import _sp11_destination

    return _sp11_destination(path, byte_count, reserve, _sync)


def measure_formatter(widths: tuple[int, ...], items: int, *, _probe=None) -> dict:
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
    from davinci._kernel import _sp11_measure_formatter

    return _sp11_measure_formatter(widths, items, _probe)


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
              items: int = 32768, *, _native=False, _probe=None, _sync=None) -> dict:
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
    from davinci._kernel import _sp11_decide

    return _sp11_decide(path, threads, runtime_cap, items, __file__, _native, _probe, _sync)


def clear_cache() -> None:
    """Clear the process calibration cache.

    Notes
    -----
    This is a unit-test and diagnostics aid; normal reports retain decisions.
    """
    from davinci._kernel import _sp10_clear_cache

    return _sp10_clear_cache()
