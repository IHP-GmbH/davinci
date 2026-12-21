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
"""Shared pytest configuration for the davinci test tree.

Three things live here: the switch that keeps benchmarks out of an
ordinary run, the switch that chooses the RUN'S DEVICE, and the
collection rule that keeps a device-only test out of a cpu run.

The performance switch
----------------------
`pytest` collects correctness tests only. The whole
``testing/performance`` tree is ignored at COLLECTION time -- not
skipped at run time -- so a default run never imports a benchmark
module and never touches its data files.

    pytest                                   # correctness only
    pytest --performance                     # correctness + every benchmark
    pytest --performance --perf-group=core   # one group
    pytest --performance --perf-group=core/interacting
    pytest --performance testing/performance/core/interacting

Where output goes
-----------------
Nowhere inside the repository. ``DAVINCI_TEST_TMP`` (default
``<system temp>/davinci-tests-<uid>-<checkout tag>``) receives pytest's
temporary directory, the byte-code cache and every benchmark result, and
the pytest cache is disabled outright. A test run leaves the working tree
unchanged. The folder must be this user's own and writable by no one
else -- a link, another user's folder or a group- or world-writable one
is refused at start-up, because the run imports byte code from it.

A PASSING run also takes its temporary files with it: at the end of the
session the basetemp and the per-worker roots (``gw0``, ``gw1``, ...)
are removed, and only the byte-code cache stays for the next run. A run
that failed or errored keeps them for debugging, and says where in a
line above its summary.

``--perf-group`` matches on the path under ``testing/performance``, so
a group is any directory level: ``core``, ``core/interacting``,
``per_command``, ``per_command/IHP``.

THE DEVICE, AND WHY THE SUITE NO LONGER SKIPS
---------------------------------------------
``--device`` chooses what the WHOLE RUN computes on:

    pytest testing/unit                 # cpu. Nothing skips. Ever.
    pytest testing/unit --device=gpu    # the SAME tests, on the gpu
    pytest testing/unit testing/gpu --device=gpu   # and the device proofs

THE GPU SUITE IS A SELECTION, NOT A COPY. There is no second set of
command tests to keep in step with the first: the gpu run collects the
same files, the same fixtures and the same stored KLayout answers, and
only ``settings.device`` differs. A test written tomorrow is a gpu test
tomorrow, with nobody remembering to copy it.

A DEVICE-ONLY TEST IS DESELECTED, NOT SKIPPED. The tests under
``testing/gpu`` prove that the OpenCL lane did the work and returned the
same answers as the CPU. That tree is ignored during a CPU run. Tests
elsewhere that carry the ``gpu`` marker are deselected during a CPU run.
They appear in neither the passed count nor the skipped one.

``--device=gpu`` with no device is an ERROR, not a skip: asking for the
gpu and silently getting the cpu is the failure mode this whole
arrangement exists to remove.

WHAT THE GPU IS. A GPU run computes on the C++ route, and its GPU work is
the route's OpenCL device lane (the one-layer distance checks and the net
extraction's joins). ``--device=gpu`` sets that lane up ONCE, at the
start of the run, on one OpenCL GPU -- ``DAVINCI_OPENCL_DEVICE`` when it
is set, else the first GPU the machine probe finds -- without the speed
test a production run makes, so every call the lane can take goes to the
GPU and the whole suite holds the lane's answers to its stored answers.
No OpenCL GPU, or a lane that will not set up on it, is a usage error.

AND EVERY TEST OF A DEVICE RUN IS TRACED. Running on the device shows
the answers are right; it does not show the device produced them. In a
``--device=gpu`` run ``testing/_devicetrace.py`` reads the lane's
counters around the call phase of every test and classes it: the LANE
answered a call; the lane DECLINED a whole check; the call was asked of
the device and answered on the host by the engine's rule (HOST CHOICE);
nothing was asked of the device (HOST); or a device answer was REJECTED
by the host's validation, which FAILS the test. The counts, the names
and the run's lane totals are printed at the end of the run
(``--device-trace-json`` also writes them).

The word is ``"gpu"`` -- see ``settings.device``. The C++ route
selects the OpenCL backend internally.
"""

import os
import sys

# NO BYTE CODE IN THE TREE. The redirection below (sys.pycache_prefix, and
# PYTHONPYCACHEPREFIX for every interpreter the run starts) comes from
# _runtemp, so _runtemp itself is imported without writing any. What it
# cannot cover is THIS file: pytest compiles and caches a conftest before a
# line of it runs, beside it in __pycache__ unless the interpreter was
# started with a prefix. Whether it was is recorded here; the end of the
# session removes that one file (_drop_own_byte_code).
_PREFIX_AT_START = bool(sys.pycache_prefix)
_WRITE_BYTE_CODE, sys.dont_write_bytecode = sys.dont_write_bytecode, True

# FIRST: the run's root and the byte-code cache's redirection are chosen
# when this module is imported, before any test module is -- see
# testing/_runtemp.py (pytest puts this folder on the path to import
# this conftest, so the module beside it imports by name).
import _runtemp  # noqa: E402
from _runtemp import WORKER as _WORKER  # noqa: E402

sys.dont_write_bytecode = _WRITE_BYTE_CODE

import pytest  # noqa: E402

pytest_plugins = ("hiercorpus.selection",)

PERF_DIR = "performance"
GPU_DIR = "gpu"

# THE SHAPE OF A PARALLEL RUN, sized to the machine rather than named.
# Measured on the 24-core laptop (2026-09-16, 7,529 tests): one process
# 144 s; 4 workers x 4 threads 71 s; 8 x 2 49 s; 12 x 2 48 s with a third
# more cpu time -- contention once every core is taken. Two threads per
# worker wins because the tests are small and every tensor op ends on a
# barrier; the budget of cores - cores//3 is the engine's own rule for
# its pool (davinci.host.resolve_threads). A worker peaks at
# 0.85 GiB, one at 1.5 GiB, so that is the memory reservation per worker.
_WORKER_THREADS = 2
_WORKER_BYTES = 1536 * 1024 * 1024
_MEM_FRACTION = 0.75
# A DEVICE RUN'S WORKERS each open an OpenCL context on the one GPU and
# keep up to 256 MiB of lane buffers on it between calls; four keep that
# well inside a laptop GPU's 8 GB.
_GPU_WORKERS = 4


def _worker_threads(config):
    """Engine threads per test worker: ``--worker-threads``, else ``_WORKER_THREADS``.

    Parameters
    ----------
    config : pytest.Config
        The session config (the controller's, or a worker's: a worker gets
        the same command line).

    Returns
    -------
    int
        At least 1.

    Notes
    -----
    ONE THREAD A WORKER is what CI asks for. On a host other work shares
    (the CI runner: 12 CPUs beside builds and suites), a worker's second
    thread is descheduled at every tensor op's barrier, so twice the
    workers at one thread each finish sooner: the whole suite in 72 s
    instead of 106 s on 12 cores of the compute server, both 10,997 passed,
    the same Python coverage line for line.
    """
    try:
        value = config.getoption("--worker-threads")
    except ValueError:
        value = None
    return max(1, int(value)) if value else _WORKER_THREADS


def _available_bytes():
    """Memory the machine can give a test run right now.

    Returns
    -------
    int
        Bytes; ``MemAvailable`` where /proc/meminfo has it, else free
        pages, else ``0`` (which sizes the run to one process).
    """
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return 0


def _idle_cores(cores):
    """Cores not busy right now, from two /proc/stat samples 0.2 s apart.

    Parameters
    ----------
    cores : int
        The core count, returned unchanged where /proc/stat is absent.

    Returns
    -------
    int
        Idle cores, rounded down -- counting the time spent in NICED work
        as idle.

    Notes
    -----
    SIZED TO THE MACHINE AS IT IS, not as it was built. A shared box
    already running two deck regressions has no thirty-two threads to
    give (measured 2026-09-16: 16 workers beside them took 260 s for a
    run that takes 48 s on an idle laptop, at a load of 120). The
    1-minute load average is the wrong gauge: it lags a minute, so right
    after one parallel run it still reports that run's workers. Two
    samples of the kernel's jiffies counters say what is busy NOW.

    NICED WORK IS NOT BUSY to a run at the default priority: a nice-19
    process has 1/68 of a nice-0 one's scheduler weight, so it yields its
    core the moment a worker wants it. Counting it as busy sized the run
    to the background instead of to the machine -- measured 2026-10-22 on
    the 48-thread runner host under background builds and suites (load
    36-47, a third of the time niced): 9 workers counting idle alone, 15
    with the niced time.
    """
    import time

    def sample():
        with open("/proc/stat", encoding="ascii") as fh:
            vals = [int(v) for v in fh.readline().split()[1:]]
        return vals[1] + vals[3] + vals[4], sum(vals)  # nice + idle + iowait, total
    try:
        idle0, total0 = sample()
        time.sleep(0.2)
        idle1, total1 = sample()
    except (OSError, ValueError, IndexError):
        return cores
    if total1 <= total0:
        return cores
    return int(cores * (idle1 - idle0) / (total1 - total0))


def _coverage_active():
    """Whether a coverage tracer is running in this process.

    Returns
    -------
    bool
        True under ``coverage run`` or a started ``Coverage`` object.
    """
    cov = sys.modules.get("coverage")
    if cov is None:
        return False
    try:
        return cov.Coverage.current() is not None
    except Exception:                          # noqa: BLE001 -- any API drift
        return False


def _coverage_blind_to_workers(config):
    """Whether a tracer is running that cannot see a worker process.

    Parameters
    ----------
    config : pytest.Config
        The session config.

    Returns
    -------
    bool
        True under a bare ``coverage run``: its tracer lives in this
        process, a worker is a subprocess it never sees, and a parallel
        run would report the controller's lines alone. False under
        ``pytest --cov``: pytest-cov starts a tracer IN EVERY WORKER and
        combines what they wrote, so that run may fan out -- which is
        what lets a coverage run take a minute instead of eight.
    """
    if not _coverage_active():
        return False
    return not config.pluginmanager.hasplugin("_cov")


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers(config):
    """How many workers ``pytest -n auto`` starts: sized to the machine.

    Parameters
    ----------
    config : pytest.Config
        The session config.

    Returns
    -------
    int
        Workers to start, or ``0`` to run in this process.

    Notes
    -----
    Two limits, the smaller wins: the thread budget (the cores IDLE right
    now minus a third, ``_WORKER_THREADS`` each) and the memory
    (``_MEM_FRACTION`` of what is available, ``_WORKER_BYTES`` each). Both
    are read from the machine at the moment of the call, so a run beside
    other work takes what is free rather than its share of a machine
    that is not free. One worker or fewer means the
    parallel machinery is not worth its startup, so the run stays
    in-process. On the device at most ``_GPU_WORKERS`` start: each worker
    opens its own OpenCL context on the one GPU (the device trace merges
    what every worker counted). It stays in-process
    for the benchmarks (timings share nothing), and under a coverage
    tracer that cannot see a worker -- a bare ``coverage run``, but not
    ``pytest --cov``. Files stay whole on a worker (``--dist loadfile``) so a
    module-scoped fixture is built once. ``optionalhook``: the spec
    belongs to xdist, and this file must load where it is not installed.
    """
    if _perf_enabled(config):
        return 0
    if _coverage_blind_to_workers(config):
        return 0
    cores = (os.process_cpu_count() if hasattr(os, "process_cpu_count")
             else os.cpu_count()) or 1
    usable = min(cores, _idle_cores(cores))
    by_cpu = max(1, usable - usable // 3) // _worker_threads(config)
    by_mem = int(_MEM_FRACTION * _available_bytes() / _WORKER_BYTES)
    workers = min(by_cpu, by_mem)
    if config.getoption("--device") == "gpu":
        workers = min(workers, _GPU_WORKERS)
    if workers <= 1:
        return 0
    if config.getoption("dist") == "no":
        config.option.dist = "loadfile"
    return workers


def _name_the_path(config, settings, switch):
    """Set the gpu switch for the whole run, in-process and for subprocesses.

    Parameters
    ----------
    config : pytest.Config
        The session config (the previous values are restored at its cleanup).
    settings : davinci.settings.Settings
        The process-wide settings.
    switch : str
        ``"off"`` (the CPU path) or ``"on"`` (the GPU path).
    """
    before, seeded = settings.gpu, os.environ.get("DAVINCI_GPU")
    settings.gpu = switch
    os.environ["DAVINCI_GPU"] = switch

    def restore():
        """Put the switch and its environment back."""
        settings.gpu = before
        if seeded is None:
            os.environ.pop("DAVINCI_GPU", None)
        else:
            os.environ["DAVINCI_GPU"] = seeded

    config.add_cleanup(restore)


def pytest_configure(config):
    """Point the temp directory outside the tree; check the device.

    Parameters
    ----------
    config : pytest.Config
        The session config.

    Raises
    ------
    pytest.UsageError
        When ``--device=gpu`` was given and there is no gpu. NOT a
        skip: asking for the device and silently getting the cpu is
        exactly the failure this suite is arranged to make impossible.
    """
    _runtemp.choose_basetemp(config)
    if config.getoption("--freeze-record"):
        # read by testing/unit/_frozen.py when the test modules import it
        os.environ["DAVINCI_FREEZE_RECORD"] = "1"
    if _WORKER:
        # A WORKER SHARES THE MACHINE with its siblings, so each pins the
        # engine's tensor pool to the per-worker budget the auto hook
        # sized the run for. The engine reads no environment variable
        # (USAGE section 15); this is the one place a host says it.
        import davinci

        davinci.settings.threads = _worker_threads(config)
    elif getattr(config.option, "numprocesses", None):
        # THE CONTROLLER of a parallel run. The reader's OpenMP regions
        # size their team from OMP_NUM_THREADS at library start, which
        # a worker cannot change once the engine is loaded -- but workers
        # inherit this environment, so it is set here, before they
        # spawn. An explicit value from the caller is respected.
        os.environ.setdefault("OMP_NUM_THREADS", str(_worker_threads(config)))
    if config.getoption("--device") == "gpu":
        # THE LANE ON ONE GPU, for the whole run -- see testing/_gpulane.py
        import _gpulane

        device, reason = _gpulane.set_up()
        if device is None:
            raise pytest.UsageError(
                f"--device=gpu, but the OpenCL device lane has no GPU: {reason}")
    # The run's device applies to every test, including the lane proofs.
    from davinci.settings import settings

    before = settings.device
    settings.device = config.getoption("--device")
    config.add_cleanup(lambda: setattr(settings, "device", before))
    # THE PATH UNDER TEST IS NAMED, never left to "auto": the engine's
    # defaults (device "auto", gpu "auto") put eligible work on a GPU
    # wherever the machine has one, and CI's runners sit beside one. A CPU
    # run tests the CPU path with the gpu switch "off" (no device library is
    # opened, every command stays on the host); a GPU run tests the GPU path
    # with "on". The environment carries the switch to every subprocess a
    # test starts. A test of "auto" itself names it.
    _name_the_path(config, settings, "on" if config.getoption("--device") == "gpu" else "off")
    # EVERY TEST OF A DEVICE RUN IS TRACED -- see testing/_devicetrace.py.
    # The module sits beside this file, which pytest puts on the path
    # when it imports this conftest; a cpu run neither imports nor
    # registers it.
    if config.getoption("--device") == "gpu":
        import _devicetrace

        _devicetrace.install(config)


def pytest_addoption(parser):
    """Register the performance switches."""
    g = parser.getgroup("davinci")
    g.addoption("--performance", action="store_true", default=False,
                help="also collect the benchmarks under testing/performance")
    g.addoption("--perf-group", action="store", default=None, metavar="PATH",
                help="restrict benchmarks to this group, e.g. "
                     "'core' or 'core/interacting'")
    g.addoption("--perf-heavy", action="store_true", default=False,
                help="also run the benchmark cells marked heavy -- these "
                     "pair the two largest operands and cost an order of "
                     "magnitude more time and memory than the rest")
    g.addoption("--device", action="store", default="cpu",
                choices=("cpu", "gpu"), metavar="cpu|gpu",
                help="what the whole run computes on. The word is the "
                     "package's -- 'gpu', not the backend's name for it")
    g.addoption("--device-trace-json", action="store", default=None,
                metavar="PATH",
                help="with --device=gpu: also write the device trace's "
                     "classes and lane totals to PATH, as JSON")
    g.addoption("--worker-threads", action="store", default=None, type=int,
                metavar="N",
                help="engine threads per parallel test worker (default "
                     f"{_WORKER_THREADS}); `-n auto` sizes the pool to the "
                     "idle cores at N threads a worker")
    g.addoption("--fast", action="store_true", default=False,
                help="run only the pinned fast subset -- "
                     "testing/fast_selection.txt. The development-cycle "
                     "and CI form of this suite; the full run is the "
                     "milestone form")
    g.addoption("--fast-budget", action="store", default=None,
                type=float, metavar="SECONDS",
                help="fail the run if it took longer than this. SIZE IT "
                     "FOR THE MACHINE: the subset is chosen against a "
                     "180 s budget on a 24-core box, and a two-core CI "
                     "runner is legitimately slower. A guard that fires "
                     "on a healthy run is a false alarm")
    g.addoption("--freeze-record", action="store_true", default=False,
                help="store the answers handed to testing/unit/_frozen.py "
                     "instead of comparing them (data/frozen/); only for "
                     "the one run that writes a module's file, serial")


def _perf_enabled(config):
    """Whether benchmarks were asked for.

    Parameters
    ----------
    config : pytest.Config
        The session config.

    Returns
    -------
    bool
        True when ``--performance`` or ``--perf-group`` was given.
    """
    return bool(config.getoption("--performance")
                or config.getoption("--perf-group"))


def pytest_ignore_collect(collection_path, config):
    """Keep the performance tree out of an ordinary run.

    Parameters
    ----------
    collection_path : pathlib.Path
        The candidate path.
    config : pytest.Config
        The session config.

    Returns
    -------
    bool or None
        True to ignore the path.

    Notes
    -----
    Ignoring beats skipping here: a skipped benchmark still has to be
    IMPORTED, and these modules resolve gigabyte data files at import
    time. Nothing under the tree is read unless it was asked for.
    """
    parts = collection_path.parts
    if GPU_DIR in parts and config.getoption("--device") == "cpu":
        # THE DEVICE PROOFS. Nothing in here has a cpu meaning -- it
        # exists to show that the gpu did the work -- so a cpu run does
        # not collect it rather than skipping it.
        return True
    if PERF_DIR not in parts:
        return None
    if not _perf_enabled(config):
        return True
    group = config.getoption("--perf-group")
    if not group:
        return None
    idx = parts.index(PERF_DIR)
    rel = "/".join(parts[idx + 1:])
    if collection_path.is_dir():
        # keep a directory that is a prefix of, or inside, the group
        return not (rel.startswith(group) or group.startswith(rel))
    return not rel.startswith(group)


def pytest_collection_modifyitems(config, items):
    """Mark the performance tree, take gpu tests out of a cpu run, apply --fast.

    Parameters
    ----------
    config : pytest.Config
        The session config.
    items : list of pytest.Item
        Everything collected, filtered in place.

    Notes
    -----
    DESELECTED, NOT SKIPPED. A test that can only run where there are
    two devices is not a test this run declined to perform; it is not
    part of this run at all. Deselection says that, and keeps the
    skipped count at zero where a skip would leave a number nobody can
    tell from a pass.
    """
    for item in items:
        if PERF_DIR in str(item.fspath).split(os.sep):
            item.add_marker(pytest.mark.performance)
    if config.getoption("--device") == "cpu":
        keep = [i for i in items if not i.get_closest_marker("gpu")]
        drop = [i for i in items if i.get_closest_marker("gpu")]
        if drop:
            config.hook.pytest_deselected(items=drop)
            items[:] = keep
    if config.getoption("--fast"):
        # THE PINNED SUBSET, applied LAST -- see testing/_fastsel.py.
        # After the device filter, so that neither run calls the other
        # run's entries stale, and as a deselection for the same reason
        # the device filter is one: this run is not declining to perform
        # those tests, they are not part of it.
        import _fastsel

        dropped = _fastsel.apply(config, items)
        if dropped:
            config.hook.pytest_deselected(items=dropped)


#: settings state that is a cache, not a choice: a probe of the machine taken
#: once and kept; restoring it would only throw the probe away
_SETTINGS_CACHES = frozenset({"_machine_probe"})


@pytest.fixture(autouse=True)
def settings_restored():
    """Every setting a test changed is back to its value before the test.

    Yields
    ------
    None
        Nothing; afterwards each ``davinci.settings`` slot that differs from
        its value at the test's start is set back.

    Notes
    -----
    A TEARDOWN THAT FAILS DOES NOT LEAVE ITS SETTINGS BEHIND. A test's own
    fixture that sets, say, ``flat_ratio_force_flattening = 0`` and restores
    it after its ``yield`` never restores it when that teardown raises first
    (a memory refusal under a cap did); every later test then ran its
    hierarchical fixtures flat. pytest runs every remaining finalizer when
    one raises, and this fixture -- autouse, defined in the root conftest, so
    set up first and torn down last -- restores the slots themselves, without
    the setters' validation or side effects, so the restore cannot fail on a
    value a test put there. Only slots that changed are written.
    """
    from davinci.settings import Settings, settings

    slots = [s for s in Settings.__slots__ if s not in _SETTINGS_CACHES]
    before = {s: getattr(settings, s) for s in slots}
    yield
    for slot, value in before.items():
        if getattr(settings, slot) is not value:
            setattr(settings, slot, value)


# THE FAST GATE'S BUDGET. A subset chosen to fit in three minutes stops
# being a fast gate the moment somebody adds a slow test to it, and the
# way that gets noticed is months later, so the run measures itself.
#
# SIZED FOR THE MACHINE, NOT THE SUITE -- the same rule the caps in the
# battery follow. The selection is chosen against 180 s on this 24-core
# box; a two-core CI runner doing the same work in 400 s is HEALTHY, and
# a guard that fails it would be a false alarm that teaches people to
# raise the number without looking. So the budget is an argument, each
# caller states its own, and neither number is baked in here.
_FAST_STARTED = {}


def pytest_sessionstart(session):
    """Start the clock for ``--fast-budget``.

    Parameters
    ----------
    session : pytest.Session
        The session.
    """
    import time

    _FAST_STARTED["t"] = time.monotonic()


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """Clear a passing run's temporary files; fail a run over its budget.

    Parameters
    ----------
    session : pytest.Session
        The session.
    exitstatus : int
        The status pytest arrived at.

    Notes
    -----
    ``trylast``: in the controller of a parallel run xdist's own hook
    shuts the workers down, and their folders are only free once it has.
    """
    _runtemp.clear_run_temp(session, exitstatus)
    _drop_own_byte_code()
    _check_fast_budget(session, exitstatus)


def _drop_own_byte_code():
    """Remove the byte code pytest wrote for this file into the tree, and its folder if empty.

    Notes
    -----
    ONLY IN A PROCESS STARTED WITHOUT A PREFIX, and only there that file:
    pytest compiled this conftest before it could redirect anything
    (``<this folder>/__pycache__/conftest.<interpreter>-pytest-<version>.pyc``).
    Every interpreter the run starts inherits PYTHONPYCACHEPREFIX
    (testing/_runtemp.py), so a worker of a parallel run, or a test's own
    pytest, never writes one. Called at the very end of the session
    (``trylast``): in a parallel run the workers are gone by then. The folder
    goes only when nothing else is left in it. O(1).
    """
    if _PREFIX_AT_START or _WORKER:
        return
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "__pycache__")
    tail = "c" if __debug__ else "o"
    name = f"conftest.{sys.implementation.cache_tag}-pytest-{pytest.__version__}.py{tail}"
    for path, remove in ((os.path.join(folder, name), os.remove), (folder, os.rmdir)):
        try:
            remove(path)
        except OSError:
            pass  # absent, or the folder holds something else: left as it is


def _check_fast_budget(session, exitstatus):
    """Fail a run that overran ``--fast-budget``.

    Parameters
    ----------
    session : pytest.Session
        The session.
    exitstatus : int
        The status pytest arrived at.

    Notes
    -----
    Only ever turns a PASS into a failure -- a run that already failed
    keeps the status it earned, because "and it was also slow" is not
    the thing to report about a broken suite.
    """
    import time

    budget = session.config.getoption("--fast-budget")
    if not budget or exitstatus != 0:
        return
    elapsed = time.monotonic() - _FAST_STARTED.get("t", time.monotonic())
    if elapsed > budget:
        session.exitstatus = 1
        tr = session.config.pluginmanager.get_plugin("terminalreporter")
        if tr is not None:
            tr.write_line(
                f"FAST BUDGET EXCEEDED: {elapsed:.1f}s > {budget:g}s. "
                "The fast subset has grown past what an edit loop will "
                "tolerate -- re-select it, do not raise the budget.",
                red=True)
