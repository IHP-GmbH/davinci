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
"""The one scaling guard of the full-port tests (owner decision 76: limit 4x per decade).

What it measures
----------------
A guard hands :func:`assert_scaling` a ``prepare(size)`` that builds a
fixture (a callable, or a context manager yielding one) and a starting size.
The guard picks the size ``N`` it times (see below) and measures two decades
with an EQUAL-FOOTPRINT SPLIT: ten distinct fixtures of ``N`` (every result
kept alive until the sample ends) against one fixture of ``10N``, and ten
fixtures of ``10N`` against one of ``100N``. Each side is the minimum over
``ROUNDS`` (7) alternating rounds. Linear work gives about 1.0 on each
decade, n log n about 1.3; the guard fails when either ratio exceeds
``DECADE_LIMIT`` (4.0) or their product exceeds ``PRODUCT_LIMIT`` (16, which
never binds before the decade limit). Quadratic work reads about 10 per
decade and ``n**1.5`` 3.2, so n**1.5 and gentler growth is NOT caught.

Why it is built so
------------------
* The engine fixes the C library's heap thresholds when it is imported
  (``_core.pyx``), which overrides the ``MALLOC_*`` variables. The guard pins
  the heap with ``mallopt`` AFTER that import (:func:`pinned_allocator`: no
  mmap, no trim, a 256 MiB top pad) and puts the engine's own values back
  afterwards, so a block above 4 MiB no longer goes back to the system and
  back again between calls, and the rest of the suite runs as shipped.
* The split runs on ONE thread -- ``settings.threads = 1`` and OpenMP's own
  thread count 1 (:func:`engine_threads`), so a kernel that sizes its team
  from OpenMP above a threshold does not start one at 100N alone -- and is
  judged in WORK, not
  time: the user-space instructions the calling thread retires, read from
  the processor's counter (:func:`_work_clock`). The same calls count the
  same whatever else the machine runs, so a ratio is the same on every run.
  Where no counter can be read (no ``perf_event_open`` for this user, or a
  virtual machine without one) it falls back to process CPU time, which
  contention from the other test workers cannot move, and the recorded
  property names the clock and why. It stays below ``TOP_SIZE`` = 2**17
  elements at 100N. Above that some kernels show a per-element step
  (measured 1 ns -> 15-30 ns, see ISSUE_SCALING_GUARDS.md) that CPU time
  cannot tell from growth in work; it is not checked here. A failing side
  gets one more batch of rounds, keeping each side's best. Sizes and
  repetitions are still calibrated in time (below).
* The size is calibrated: ``N`` shrinks from the guard's starting size until
  one call takes about 0.2 ms (never below n // 16 for that) and the 100N
  fixture (with its result) fits 3 MiB; a slow build never shrinks it, within ``max_size`` (default
  ``TOP_SIZE``). Where a call is far below a timer sample, each fixture is
  called ``reps`` times so one side of a sample takes at least 2 ms.
* A guard whose fixtures live in files (``prepare`` closes over a path) builds
  each fixture again for every sample instead of keeping 21 of them: two
  fixtures of one size write the same file, and the reader maps it.
* A kernel that counts its own work is checked on the count instead:
  :func:`assert_work_scaling` (deterministic, so it keeps the tight limits
  ``WORK_DECADE_LIMIT`` 1.8 and ``WORK_PRODUCT_LIMIT`` 2.5).
* A constant-time access guard (``constant=True``) times one fixture per
  decade and fails when the per-call time grows more than ``CONSTANT_LIMIT``
  (4.0) in either decade.
"""

import ctypes
import functools
import gc
import os
import sys
import threading
import warnings
from contextlib import ExitStack, contextmanager, nullcontext
from math import ceil, inf
from time import perf_counter, process_time

import numpy as np
import pytest

DECADE_LIMIT = 4.0
PRODUCT_LIMIT = 16.0
CONSTANT_LIMIT = 4.0
WORK_DECADE_LIMIT = 1.8
WORK_PRODUCT_LIMIT = 2.5
ROUNDS = 7
SAMPLE_SECONDS = 0.002
CALL_SECONDS = 0.0002
BUILD_SECONDS = 0.001
TOP_SIZE = 1 << 17
MAX_REPS = 1 << 17
FIXTURES = 10
CACHE_BYTES = 3 << 20
BATCHES = 2

M_TRIM_THRESHOLD, M_TOP_PAD, M_MMAP_THRESHOLD, M_MMAP_MAX = -1, -2, -3, -4
INT_MAX = 2 ** 31 - 1
GLIBC_DEFAULTS = {M_TRIM_THRESHOLD: 128 << 10, M_TOP_PAD: 128 << 10, M_MMAP_THRESHOLD: 128 << 10, M_MMAP_MAX: 65536}

# perf_event_open (Linux): the hardware instruction counter of the calling thread, user space only, PINNED (always
# counting, or the read returns nothing: never a multiplexed estimate)
PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS, PERF_FLAG_FD_CLOEXEC = 0, 1, 8
PERF_PINNED, PERF_EXCLUDE_KERNEL, PERF_EXCLUDE_HV = 1 << 2, 1 << 5, 1 << 6
PERF_EVENT_OPEN = {"x86_64": 298, "aarch64": 241}


class _PerfEventAttr(ctypes.Structure):
    """The first, 64-byte form of ``struct perf_event_attr``, which every kernel accepts."""

    _fields_ = [("type", ctypes.c_uint32), ("size", ctypes.c_uint32), ("config", ctypes.c_uint64),
                ("sample_period", ctypes.c_uint64), ("sample_type", ctypes.c_uint64),
                ("read_format", ctypes.c_uint64), ("flags", ctypes.c_uint64),
                ("wakeup_events", ctypes.c_uint32), ("bp_type", ctypes.c_uint32), ("config1", ctypes.c_uint64)]


def _read_count(fd):
    """The instructions counted so far on ``fd``."""
    data = os.read(fd, 8)
    if len(data) != 8:
        raise RuntimeError("the instruction counter is not counting (pinned event descheduled)")
    return float(int.from_bytes(data, sys.byteorder))


def _instruction_counter():
    """``(fd, None)``: a counter of the user-space instructions the calling thread retires; or ``(None, why)``."""
    number = PERF_EVENT_OPEN.get(os.uname().machine)
    if number is None:
        return None, f"no perf_event_open on {os.uname().machine}"
    attr = _PerfEventAttr(type=PERF_TYPE_HARDWARE, size=ctypes.sizeof(_PerfEventAttr),
                          config=PERF_COUNT_HW_INSTRUCTIONS, flags=PERF_PINNED | PERF_EXCLUDE_KERNEL | PERF_EXCLUDE_HV)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    fd = libc.syscall(ctypes.c_long(number), ctypes.byref(attr), ctypes.c_long(0), ctypes.c_long(-1),
                      ctypes.c_long(-1), ctypes.c_ulong(PERF_FLAG_FD_CLOEXEC))
    if fd < 0:
        return None, f"perf_event_open: {os.strerror(ctypes.get_errno())}"
    try:
        _read_count(fd)
    except (OSError, RuntimeError) as exc:
        os.close(fd)
        return None, str(exc)
    return fd, None


_WORK_CLOCKS = {}


def _work_clock():
    """``(clock, name)``: what the ratios are judged in, for the calling thread.

    The thread's user-space instructions where the processor's counter can be read ("instructions": the same calls
    count the same on every run), else process CPU time, named with the reason ("cpu time (<why>)").
    """
    thread = threading.get_ident()
    if thread not in _WORK_CLOCKS:
        fd, why = _instruction_counter()
        _WORK_CLOCKS[thread] = ((process_time, f"cpu time ({why})") if fd is None
                                else (functools.partial(_read_count, fd), "instructions"))
    return _WORK_CLOCKS[thread]


class _MallInfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in (
        "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]


def _libc():
    libc = ctypes.CDLL(None)
    libc.mallinfo2.restype = _MallInfo
    libc.mallopt.argtypes = (ctypes.c_int, ctypes.c_int)
    return libc


def _in_use():
    """Bytes the C library's allocator hands out right now (heap and mapped blocks)."""
    info = _libc().mallinfo2()
    return info.uordblks + info.hblkhd


def _mapped_blocks():
    return _libc().mallinfo2().hblks


def _mallopt(option, value):
    if _libc().mallopt(option, value) != 1:
        raise RuntimeError(f"mallopt({option}, {value}) was refused")


@contextmanager
def pinned_allocator():
    """Keep freed heap memory in the process for the length of a measurement.

    Called after ``import davinci``: the engine's own thresholds (a 4 MiB trim
    and a 32 MiB mmap threshold, ``davinci._core.MALLOC_THRESHOLDS``) were set
    at that import and are put back on exit.
    """
    from davinci import _core

    trim, mmap = _core.MALLOC_THRESHOLDS
    try:
        _mallopt(M_MMAP_MAX, 0)
        _mallopt(M_TRIM_THRESHOLD, INT_MAX)
        _mallopt(M_TOP_PAD, 256 << 20)
        yield
    finally:
        _mallopt(M_TOP_PAD, GLIBC_DEFAULTS[M_TOP_PAD])
        _mallopt(M_MMAP_MAX, GLIBC_DEFAULTS[M_MMAP_MAX])
        _mallopt(M_MMAP_THRESHOLD, mmap or GLIBC_DEFAULTS[M_MMAP_THRESHOLD])
        _mallopt(M_TRIM_THRESHOLD, trim or GLIBC_DEFAULTS[M_TRIM_THRESHOLD])
        _libc().malloc_trim(0)


@contextmanager
def engine_threads(count):
    """Run with ``davinci.settings.threads`` AND the geometry core's OpenMP thread count set to ``count``, then
    restore both.

    ``settings.threads`` reaches OpenMP only when a routed command syncs it; a kernel a guard calls directly
    sizes its team from OpenMP's own count (``omp_get_max_threads``), many only above a size threshold. Left
    at the run's count, such a kernel starts a team at the largest size alone, and its threads' share and
    spin-waits land in that size's process CPU time: a growth the work does not have.
    """
    from davinci import _kernel
    from davinci.settings import settings

    before, team = settings.threads, _kernel.max_threads()
    settings.threads = count
    _kernel.set_threads(count)
    try:
        yield
    finally:
        settings.threads = before
        _kernel.set_threads(team)


def _context(fixture):
    return fixture if hasattr(fixture, "__enter__") else nullcontext(fixture)


def _holds_files(prepare, depth=3):
    """True when ``prepare`` closes over a path: its fixtures live in files."""
    if isinstance(prepare, os.PathLike):
        return True
    if isinstance(prepare, str):
        return prepare.startswith("/") and os.path.exists(prepare)
    if depth == 0:
        return False
    if isinstance(prepare, functools.partial):
        parts = (prepare.func, *prepare.args, *prepare.keywords.values())
    else:
        parts = []
        for cell in getattr(prepare, "__closure__", None) or ():
            try:
                parts.append(cell.cell_contents)
            except ValueError:
                continue
    return any(_holds_files(part, depth - 1) for part in parts)


class _Level:
    """``count`` fixtures of one size: built once, or built for each pass and closed after their calls."""

    def __init__(self, prepare, size, count, cached, stack, fresh=False, calls=None):
        self.prepare, self.size, self.count, self.cached, self.fresh = prepare, size, count, cached, fresh
        self.calls = calls
        if cached and calls is None:
            self.calls = [stack.enter_context(_context(prepare(size))) for _ in range(count)]
            for call in self.calls:
                call()

    def head(self):
        """The first fixture alone, as a level of its own."""
        calls = None if self.calls is None else self.calls[:1]
        return _Level(self.prepare, self.size, 1, self.cached, None, self.fresh, calls)

    def _timed(self, call, reps, clock):
        out = None
        start = clock()
        for _ in range(reps):
            out = call()
        return clock() - start, out

    def seconds(self, reps, clock):
        """Time of ``reps`` calls on each fixture, every last result alive until the end."""
        held, total = [], 0.0
        for index in range(self.count):
            if self.cached:
                took, out = self._timed(self.calls[index], reps, clock)
            else:
                with _context(self.prepare(self.size)) as call:
                    if not self.fresh:
                        call()
                    took, out = self._timed(call, reps, clock)
            total += took
            held.append(out)
        held.clear()
        return total


def _probe(prepare, size, fresh):
    """Best seconds of one call, seconds one fixture takes to build, and bytes it holds with its result."""
    best, built, held = inf, inf, 0
    for _ in range(3 if fresh else 1):
        before = _in_use()
        start = perf_counter()
        with _context(prepare(size)) as call:
            built = min(built, perf_counter() - start)
            for _ in range(1 if fresh else 3):
                start = perf_counter()
                out = call()
                best = min(best, perf_counter() - start)
            held = max(held, _in_use() - before)
            del out
    return best, built, held


def _pick_size(prepare, n, fresh, limit, minimum):
    """The size ``N`` to time: ``n``, shrunk until a call is cheap and 100N fits the L2 cache.

    A slow BUILD never shrinks it (a file-based fixture would end at the minimum, where a fixed per-call cost
    hides a quadratic term); call time shrinks it to at most ``n // 16``, memory to ``minimum``. A shrink that
    does not bring the call or the footprint down by 30 % (fixed cost, fixed state) is undone and not repeated.
    Returns a multiple of 16 (fixtures such as ``n // 4`` sizes need one) unless ``minimum`` is smaller.
    """
    top = max(minimum, (TOP_SIZE if limit is None else limit) // 100 // 16 * 16)
    floor = min(n, max(minimum, n // 16))
    size, memory, calls, last = min(n, top), True, True, None
    for _ in range(5):
        call, build, held = _probe(prepare, size, fresh)
        if last is not None and ((last[2] and held > 0.7 * last[1]) or (last[3] and call > 0.7 * last[4])):
            size, memory, calls = last[0], memory and not last[2], calls and not last[3]
            last = None
            continue
        slow, crowd = call / CALL_SECONDS if calls else 0, held * 100 / CACHE_BYTES if memory else 0
        low = minimum if crowd >= slow else floor
        if (slow > 2 or crowd > 1) and size > low:
            smaller = max(low, int(size / max(slow, crowd, 1.25)) // 16 * 16)
            if smaller >= size:
                break
            last, size = (size, held, crowd > 1 and crowd >= slow, slow > 2 and slow > crowd, call), smaller
        elif fresh and call < CALL_SECONDS / 8 and build < BUILD_SECONDS / 2 and 2 * size <= min(4 * n, top):
            size *= 2
        else:
            break
    return size


def _reps(level, fresh):
    if fresh:
        return 1
    seconds = min(level.seconds(1, perf_counter) for _ in range(2))
    return max(1, min(MAX_REPS, ceil(SAMPLE_SECONDS / max(seconds, 1e-9))))


def _rounds(decades, clock, rounds, best):
    """Fold ``rounds`` more alternating rounds into ``best``, the best seconds per side of each decade."""
    for turn in range(rounds):
        for index, (small, big, reps) in enumerate(decades):
            sides = (small, big) if turn % 2 == 0 else (big, small)
            taken = {id(side): side.seconds(reps, clock) for side in sides}
            best[2 * index] = min(best[2 * index], taken[id(small)])
            best[2 * index + 1] = min(best[2 * index + 1], taken[id(big)])
    return best


def _ratios(best):
    return [max(best[i + 1], 1e-9) / max(best[i], 1e-9) for i in range(0, len(best), 2)]


def _acceptable(ratios):
    return max(ratios) <= DECADE_LIMIT and (len(ratios) < 2 or ratios[0] * ratios[1] <= PRODUCT_LIMIT)


def _settle(decades, clock, rounds):
    """Ratios and best seconds per side after ``rounds`` rounds; a failing set gets one more batch, keeping every side's best."""
    best = [inf] * (2 * len(decades))
    for _ in range(BATCHES):
        ratios = _ratios(_rounds(decades, clock, rounds, best))
        if _acceptable(ratios):
            break
    return ratios, best


def _split_ratios(prepare, size, fresh, cached):
    """Decade ratios in work (:func:`_work_clock`) on the current single engine thread, and the work per call at N and
    at 100N."""
    clock = _work_clock()[0]
    with ExitStack() as stack:
        small = _Level(prepare, size, FIXTURES, cached, stack, fresh)
        mid = _Level(prepare, 10 * size, FIXTURES, cached, stack, fresh)
        large = _Level(prepare, 100 * size, 1, cached, stack, fresh)
        reps = (_reps(small, fresh), _reps(mid, fresh))
        decades = [(small, mid.head(), reps[0]), (mid, large, reps[1])]
        ratios, best = _settle(decades, clock, ROUNDS)
        return ratios, (best[0] / (FIXTURES * reps[0]), best[3] / reps[1])


def _constant_ratios(prepare, size, cached):
    """Per-call work growth of one fixture per decade, on one engine thread, and the work per call at N and 100N."""
    clock = _work_clock()[0]
    with ExitStack() as stack:
        levels = [_Level(prepare, size * 10 ** k, 1, cached, stack) for k in range(3)]
        reps = [_reps(level, False) for level in levels]
        best = [inf] * 3
        for batch in range(BATCHES):
            for turn in range(ROUNDS):
                for k in (range(3) if turn % 2 == 0 else reversed(range(3))):
                    best[k] = min(best[k], levels[k].seconds(reps[k], clock) / reps[k])
            ratios = [max(best[k + 1], 1e-12) / max(best[k], 1e-12) for k in range(2)]
            if max(ratios) <= CONSTANT_LIMIT:
                break
    return ratios, (best[0], best[2])


def _record(**values):
    """Attach the sizes and ratios to the running test (they land in the junit file as one property)."""
    frame = sys._getframe(1)
    while frame is not None:
        item = frame.f_locals.get("pyfuncitem")
        if item is not None and hasattr(item, "user_properties"):
            item.user_properties.append(("scaling", " ".join(f"{key}={value}" for key, value in values.items())))
            return
        frame = frame.f_back


def _label():
    return os.environ.get("PYTEST_CURRENT_TEST", "?").split(" ")[0]


def _judge(kind, size, ratios):
    first, second = ratios
    print(f"scaling {_label()} {kind} N={size} decades {first:.2f} {second:.2f} product {first * second:.2f}")
    assert first <= DECADE_LIMIT and second <= DECADE_LIMIT and first * second <= PRODUCT_LIMIT, (
        f"N={size}: {kind} ratios N->10N {first:.2f}, 10N->100N {second:.2f}, product {first * second:.2f}; "
        f"limits {DECADE_LIMIT} per decade, {PRODUCT_LIMIT} for the product")


def assert_scaling(prepare, n, *, fresh=False, cached=None, constant=False, max_size=None, minimum=16):
    """Fail when ``prepare``'s calls grow faster than linearly over two decades.

    Parameters
    ----------
    prepare : callable
        ``prepare(size)`` returns the call to time, or a context manager that
        yields it. The call must do work proportional to ``size`` (or, with
        ``constant``, a fixed amount).
    n : int
        The size to start from; it is only ever reduced, or doubled up to
        fourfold for a ``fresh`` guard whose call is too short to time.
    fresh : bool
        Every call consumes its fixture: a new one is built for each timed call.
    cached : bool, optional
        Keep the fixtures between samples. Default: yes, unless ``fresh`` or
        ``prepare`` closes over a path.
    constant : bool
        The call is an access that must not slow down as the table grows.
    max_size : int, optional
        The largest fixture size allowed (the one at 100N).
    minimum : int
        The smallest ``N`` the calibration may reach.
    """
    cached = (not fresh and not _holds_files(prepare)) if cached is None else cached
    minimum = min(minimum, n)
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        with pinned_allocator(), engine_threads(1):
            size = _pick_size(prepare, n, fresh, max_size, minimum)
            if constant:
                ratios, calls = _constant_ratios(prepare, size, cached)
            else:
                ratios, calls = _split_ratios(prepare, size, fresh, cached)
    finally:
        gc.collect()
        if enabled:
            gc.enable()
    clock = _work_clock()[1]
    # the work per call at N and 100N: instructions, or CPU microseconds
    per_call = ({"c_N_ins": f"{calls[0]:.0f}", "c_100N_ins": f"{calls[1]:.0f}"} if clock == "instructions"
                else {"c_N_us": f"{calls[0] * 1e6:.1f}", "c_100N_us": f"{calls[1] * 1e6:.1f}"})
    _record(mode="constant" if constant else "split", start=n, N=size, at_minimum=size <= minimum,
            r1=f"{ratios[0]:.2f}", r2=f"{ratios[1]:.2f}", **per_call, clock=clock.replace(" ", "_"))
    if constant:
        _judge_constant(size, ratios, clock)
    else:
        _judge(f"one-thread {clock}", size, ratios)


def _judge_constant(size, ratios, clock):
    print(f"scaling {_label()} constant N={size} decades {ratios[0]:.2f} {ratios[1]:.2f} ({clock})")
    assert max(ratios) <= CONSTANT_LIMIT, (
        f"N={size}: per-call time grew {ratios[0]:.2f}x (N->10N) and {ratios[1]:.2f}x (10N->100N), judged in {clock}; "
        f"limit {CONSTANT_LIMIT}x per decade")


def assert_access_scaling(prepare, size, *, constant=False, **options):
    """:func:`assert_scaling` for an access guard: ``constant`` for a fixed-cost lookup."""
    assert_scaling(prepare, size, constant=constant, **options)


def assert_work_scaling(work, n, keys=None):
    """Fail when a kernel's own work counters grow faster than the input.

    Parameters
    ----------
    work : callable
        ``work(size)`` runs the kernel on a fixture of ``size`` and returns the
        counters it reports, a mapping of name to int.
    n : int
        ``N``; the counters are read at ``N``, ``10N`` and ``100N``.
    keys : iterable of str, optional
        The counters to judge (default: all of the first reading).
    """
    readings = [work(n * 10 ** k) for k in range(3)]
    for key in (readings[0] if keys is None else keys):
        per = [readings[k][key] / (n * 10 ** k) for k in range(3)]
        first = per[1] / per[0] if per[0] else 1.0
        second = per[2] / per[1] if per[1] else 1.0
        print(f"scaling {_label()} work {key} N={n} decades {first:.2f} {second:.2f}")
        assert first <= WORK_DECADE_LIMIT and second <= WORK_DECADE_LIMIT and first * second <= WORK_PRODUCT_LIMIT, (
            f"counter {key} at N={n}: per-element growth {first:.2f} (N->10N), {second:.2f} (10N->100N)")


def _quadratic(n):
    return lambda: sum(range(n * n // 64))


def _hidden_quadratic(n):
    """A fixed 50 us per call plus an n^2 term that is about 5 % of the call at the starting size."""
    return lambda: (sum(range(3300)), sum(range(n * n // 24)))


def _linear(n):
    column = np.arange(n, dtype=np.int64)
    return lambda: column.sum()


def _n_log_n(n):
    column = np.random.default_rng(n).permutation(n)
    return lambda: np.sort(column)


def test_linear_work_passes():
    assert_scaling(_linear, 2_000)


def test_n_log_n_work_passes():
    assert_scaling(_n_log_n, 2_000)


def test_a_quadratic_term_behind_a_fixed_cost_per_call_still_fails():
    with pytest.raises(AssertionError, match="ratios"):
        assert_scaling(_hidden_quadratic, 64)


def test_work_growing_as_n_squared_fails():
    with pytest.raises(AssertionError, match="ratios"):
        assert_scaling(_quadratic, 2_048, max_size=1 << 13)


def test_a_constant_access_passes_and_a_scan_per_access_fails():
    def table(n):
        values = dict.fromkeys(range(n), 1)
        return lambda: values[n // 2]

    def scan(n):
        values = list(range(n))
        return lambda: sum(values)

    assert_scaling(table, 2_000, constant=True)
    with pytest.raises(AssertionError, match="per-call time grew"):
        assert_scaling(scan, 2_000, constant=True)


def test_consumed_fixtures_are_built_for_each_call():
    built = []

    def prepare(n):
        built.append(n)
        data = list(range(n))
        return lambda: sum(data)

    assert_scaling(prepare, 2_000, fresh=True)
    assert len(built) > 20 * ROUNDS


def test_the_work_counter_guard_sees_quadratic_counts():
    assert_work_scaling(lambda size: {"steps": 3 * size}, 100)
    with pytest.raises(AssertionError, match="per-element growth"):
        assert_work_scaling(lambda size: {"steps": size * size}, 100)


def test_the_guards_judge_in_instructions_or_name_why_not():
    """Where the processor's counter can be read, a call's count grows with its work and repeats exactly
    (to 1 %); elsewhere the guards fall back to process CPU time and say why."""
    clock, name = _work_clock()
    print(f"scaling clock: {name}")
    if name != "instructions":
        assert clock is process_time and name.startswith("cpu time (") and len(name) > len("cpu time ()")
        # said in the run's warnings summary: the guards on this machine are not deterministic
        warnings.warn(f"the scaling guards judge in {name}", UserWarning)
        return

    def count(size):
        column = np.arange(size, dtype=np.int64)
        column.sum()
        start = clock()
        column.sum()
        return clock() - start

    small, large = count(1 << 16), count(1 << 20)
    assert 4 <= large / small <= 32, (small, large)
    assert abs(count(1 << 20) - large) <= 0.01 * large, large
    assert _work_clock() == (clock, name)


def test_the_allocator_pin_is_held_and_released():
    big = 40 << 20

    def mapped_by_one_allocation(size=big):
        before = _mapped_blocks()
        block = np.empty(size, np.uint8)
        grown = _mapped_blocks() - before
        del block
        return grown

    assert mapped_by_one_allocation() == 1
    with pinned_allocator():
        assert mapped_by_one_allocation() == 0
    # Released: a block past the mmap threshold maps again. The C library serves a request from a
    # free heap chunk before it considers mmap, and the pinned block (with its 256 MiB top pad) stays
    # a free chunk whenever anything was allocated above it meanwhile, so the check asks for more
    # than that chunk can hold (it maps no pages: np.empty touches none).
    assert mapped_by_one_allocation(big + (512 << 20)) == 1


def test_engine_threads_are_set_and_restored():
    from davinci import _kernel
    from davinci.settings import settings

    before, prior = settings.threads, _kernel.max_threads()
    _kernel.set_threads(3)
    try:
        with engine_threads(1):
            assert settings.threads == 1
            # what a kernel called directly sizes its team from
            assert _kernel.max_threads() == 1
        assert settings.threads == before and _kernel.max_threads() == 3
    finally:
        _kernel.set_threads(prior)
