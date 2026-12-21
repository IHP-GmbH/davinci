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
"""Every test of a device run, traced for the work the OpenCL lane took.

WHY THE WHOLE RUN. ``--device=gpu`` proves the ANSWERS are right on a GPU
run -- the same tests, the same stored KLayout answers. It cannot prove the
GPU produced them, because the C++ kernels answer every call the lane does
not, with the same rows. This plugin records, for every test, what the
lane did while the test ran.

WHAT IT READS. A GPU run computes on the C++ route; the GPU's share is the
route's OpenCL device lane (``src/kernel/checks/lane/lane.hpp``): the
one-layer distance checks and the net extraction's joins. The lane counts
its own work (``davinci._kernel.lane_counters``) and the route counts, per
command, the calls the lane answered and the calls asked of the device that
the CPU answered (``davinci._cppgpu.device_counts`` /
``fallback_counts``). The CALL phase of every test is bracketed by two
readings of those counters; setup and teardown are not attributed to the
test (they are in the run's totals).

FIVE CLASSES, and every test lands in exactly one:

  LANE        the lane answered at least one call (a distance check or a
              net join). The lane's own rows were used.
  DECLINED    a call was offered to the lane and the lane handed the whole
              check back to the C++ kernels -- a coordinate outside its
              exact window, over the device budget, ``whole_edges``, a
              device error. Reported by command, never failed.
  HOST CHOICE a call was asked of the device and the route answered it on
              the host by the engine's rule: a two-layer or own-polygon
              check (not on the lane), or the native measured choice kept
              it on the CPU. Reported by command, never failed: the device
              is used where it is measured faster and nowhere else.
  HOST        nothing was asked of the device: every command of the test
              ran in C++ on the host, as on a CPU run (the route's design
              for everything but the lane's operations). Counted by module.
  REJECTED    a device answer failed the host's validation
              (``rejected_answers``; the CPU recomputed it, so the test's
              own answer may still be right). THE TEST FAILS: the device
              computed a wrong answer, and that is a defect to find, not a
              recovered state to report.

Read-back failures (rows the device answered but could not hand back; the
CPU answered) are named under their own heading too -- several tests cause
them on purpose to show the recovery.

THE SUMMARY at the end of the run gives the counts, names every test
outside LANE and HOST, and the run's totals; ``--device-trace-json PATH``
also writes them as JSON (``testing/gpu_checks.py`` reads it). A parallel
run (``-n``) merges what every worker saw.
"""

import collections
import json
import textwrap

import pytest

# The name this plugin registers under, so a second registration is
# refused rather than duplicated.
PLUGIN = "davinci-device-trace"

# How the summary wraps a list of test names.
WIDTH = 78

# The lane counters the trace reads, by the name it reports them under.
LANE_FIELDS = {"lane_calls": "calls", "net_joins": "net_joins", "declined": "declined",
               "rejected_answers": "rejected_answers",
               "read_back_failures": "read_back_failures",
               "device_markers": "device_markers", "host_subjects": "host_subjects"}

# The counters a test's detail names, and the words it names them with.
LABELS = {"lane_calls": "lane calls", "net_joins": "net joins", "declined": "declined",
          "rejected_answers": "rejected answers", "read_back_failures": "read-back failures"}

# The key a worker hands its tallies back under (pytest-xdist's workeroutput).
WORKER_KEY = "davinci_device_trace"

# The classes, in the order the summary prints them.
CLASSES = ("lane", "declined", "host_choice", "host", "rejected")


def install(config):
    """Register the tracer for a device run.

    Parameters
    ----------
    config : pytest.Config
        The session config; the tracer reads ``--device`` and
        ``--device-trace-json`` from it.

    Notes
    -----
    Called from the root conftest's ``pytest_configure``, and a no-op in a
    CPU run: there the lane is never asked, and there is nothing to trace.
    """
    if config.getoption("--device") != "gpu":
        return
    if config.pluginmanager.has_plugin(PLUGIN):
        return
    config.pluginmanager.register(DeviceTrace(config), PLUGIN)


class Readings:
    """The lane's and the route's counters, read without anything a test patched.

    The functions are bound when the tracer is made, so a test that
    replaces ``_kernel.lane_counters`` with a stub (to show how a run
    reports a rejected answer) does not make the trace see the stub.
    """

    def __init__(self):
        """Bind the three counter functions."""
        from davinci import _cppgpu, _kernel

        self.lane_counters = _kernel.lane_counters
        self.device_counts = _cppgpu.device_counts
        self.fallback_counts = _cppgpu.fallback_counts

    def read(self):
        """One reading of every counter.

        Returns
        -------
        dict
            The :data:`LANE_FIELDS` values, and ``device`` / ``fallback``:
            per command, the calls the lane answered and the calls asked of
            the device that the CPU answered.
        """
        lane = self.lane_counters()
        reading = {name: int(lane.get(field, 0)) for name, field in LANE_FIELDS.items()}
        # the commands by NAME: a test of the counters themselves may key them by any
        # object (an int, a str subclass, one whose hash it later refuses); iterating the
        # snapshot never hashes a key, and names sort and compare whatever the objects were
        reading["device"] = _by_name(self.device_counts())
        reading["fallback"] = _by_name(self.fallback_counts())
        return reading


def _by_name(counts):
    """A per-command count table keyed by each command's ``str``, counts of one name summed.

    Parameters
    ----------
    counts : dict
        Command to calls, as the route keeps them.

    Returns
    -------
    dict
        Name to calls.
    """
    named = {}
    for command, calls in counts.items():  # loop-ok: the few commands a run names
        named[str(command)] = named.get(str(command), 0) + calls
    return named


def difference(after, before):
    """What happened between two readings.

    Parameters
    ----------
    after, before : dict
        Two :meth:`Readings.read` answers.

    Returns
    -------
    dict
        The same keys; each count the growth (never below zero), each
        per-command table only the commands that grew.
    """
    delta = {name: max(0, after[name] - before[name]) for name in LANE_FIELDS}
    for table in ("device", "fallback"):
        grown = {cmd: n - before[table].get(cmd, 0) for cmd, n in after[table].items()}
        delta[table] = {cmd: n for cmd, n in grown.items() if n > 0}
    return delta


def classify(delta):
    """The class of one test, from what happened during its call.

    Parameters
    ----------
    delta : dict
        A :func:`difference`.

    Returns
    -------
    str
        One of :data:`CLASSES`.
    """
    if delta["rejected_answers"]:
        return "rejected"
    if delta["lane_calls"] or delta["net_joins"]:
        return "lane"
    if delta["declined"]:
        return "declined"
    if delta["fallback"]:
        return "host_choice"
    return "host"


class DeviceTrace:
    """The run-wide tracer: two readings per test call, five classes.

    Attributes
    ----------
    tests : dict
        Class to ``{node id: detail}``; the detail names the commands
        involved (empty for HOST).
    totals : dict
        The run's lane counters and per-command tables, summed.
    devices : set of str
        The lane's device descriptions every process reported.
    """

    def __init__(self, config):
        """Start every tally empty.

        Parameters
        ----------
        config : pytest.Config
            The session config.
        """
        self.config = config
        self.json_path = config.getoption("--device-trace-json")
        self.readings = Readings()
        self.tests = {name: {} for name in CLASSES}
        self.totals = {name: 0 for name in LANE_FIELDS}
        self.totals.update(device={}, fallback={})
        self.devices = set()
        self.session_start = None

    def pytest_sessionstart(self, session):
        """Read the counters once before any test.

        Parameters
        ----------
        session : pytest.Session
            The session (unused).
        """
        del session
        self.session_start = self.readings.read()

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item):
        """Run one test's call phase between two counter readings.

        Parameters
        ----------
        item : pytest.Item
            The test about to run.

        Yields
        ------
        object
            The call's outcome, passed through.

        Raises
        ------
        AssertionError
            When a device answer was rejected during the call (and the
            test did not fail on its own first).
        """
        before = self.readings.read()
        try:
            result = yield
        finally:
            delta = difference(self.readings.read(), before)
            kind = classify(delta)
            self.tests[kind][item.nodeid] = _detail(delta)
        if kind == "rejected":
            raise AssertionError(
                f"{delta['rejected_answers']} device answer(s) failed the host's validation "
                f"during this test (rejected_answers); the CPU recomputed them -- a device "
                f"defect: {_detail(delta)}")
        return result

    def pytest_sessionfinish(self, session):
        """Add this process's session totals; a worker hands everything back.

        Parameters
        ----------
        session : pytest.Session
            The session.
        """
        from davinci import _kernel

        if self.session_start is not None:
            whole = difference(self.readings.read(), self.session_start)
            _add_totals(self.totals, whole)
        if any(self.tests.values()):
            # a process that ran tests says which device its lane chose (an
            # xdist controller runs none)
            self.devices.add(_kernel.lane_device() or "lane not set up")
        workeroutput = getattr(session.config, "workeroutput", None)
        if workeroutput is not None:
            workeroutput[WORKER_KEY] = json.dumps(self.as_dict())

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        """Merge one worker's tallies into the controller's.

        Parameters
        ----------
        node : object
            The worker (pytest-xdist's ``WorkerController``).
        error : object
            Its error, if it crashed (unused: a crashed worker's tests are
            failures of their own).
        """
        del error
        text = getattr(node, "workeroutput", {}).get(WORKER_KEY)
        if not text:
            return
        data = json.loads(text)
        for kind in CLASSES:                       # loop-ok: five classes
            self.tests[kind].update(data["tests"][kind])
        _add_totals(self.totals, data["totals"])
        self.devices.update(data["devices"])

    def as_dict(self):
        """Everything this tracer holds, as JSON-ready values.

        Returns
        -------
        dict
            ``tests`` (class to node id to detail), ``counts`` (class to
            number of tests), ``totals`` and ``devices``.
        """
        return {"tests": self.tests,
                "counts": {kind: len(self.tests[kind]) for kind in CLASSES},
                "totals": self.totals, "devices": sorted(self.devices)}

    def pytest_terminal_summary(self, terminalreporter):
        """Print the counts, the totals, and every test outside LANE and HOST.

        Parameters
        ----------
        terminalreporter : _pytest.terminal.TerminalReporter
            Where the summary goes.

        Notes
        -----
        Also writes ``--device-trace-json`` when given -- in the controller
        of a parallel run, or in the one process of a serial one; never in
        a worker.
        """
        if hasattr(self.config, "workerinput"):
            return
        tr = terminalreporter
        counts = {kind: len(self.tests[kind]) for kind in CLASSES}
        tr.section(f"device trace: {sum(counts.values())} tests traced on the gpu")
        tr.line(f"  LANE        {counts['lane']:6d}  the OpenCL lane answered at least one call")
        tr.line(f"  DECLINED    {counts['declined']:6d}  the lane handed a whole check back to the C++ kernels")
        tr.line(f"  HOST CHOICE {counts['host_choice']:6d}  asked of the device, answered on the host by the engine's rule")
        tr.line(f"  HOST        {counts['host']:6d}  nothing asked of the device (the C++ route on the host)")
        tr.line(f"  REJECTED    {counts['rejected']:6d}  a device answer failed validation (the test FAILED)")
        t = self.totals
        tr.line(f"-- run totals: lane calls {t['lane_calls']}, net joins {t['net_joins']}, "
                f"declined {t['declined']}, rejected answers {t['rejected_answers']}, "
                f"read-back failures {t['read_back_failures']}, device markers {t['device_markers']}, "
                f"subjects handed back {t['host_subjects']}")
        tr.line(f"-- lane device(s): {'; '.join(sorted(self.devices)) or 'none reported'}")
        tr.line(f"-- answered on the lane, per command: {_table(t['device'])}")
        tr.line(f"-- asked of the device, answered on the host, per command: {_table(t['fallback'])}")
        for kind, title in (("rejected", "REJECTED"), ("declined", "DECLINED"),
                            ("host_choice", "HOST CHOICE")):
            _named(tr, title, self.tests[kind])
        _by_module(tr, "LANE", self.tests["lane"])
        _by_module(tr, "HOST", self.tests["host"])
        failures = {node: d for kind in CLASSES for node, d in self.tests[kind].items()
                    if "read-back failures" in d}
        _named(tr, "READ-BACK FAILURES (the CPU answered)", failures)
        if self.json_path:
            with open(self.json_path, "w", encoding="utf-8") as fh:
                json.dump(self.as_dict(), fh, indent=1, sort_keys=True)
            tr.line(f"-- device trace written to {self.json_path}")


def _add_totals(totals, delta):
    """Add one difference (or one worker's totals) into the run's totals.

    Parameters
    ----------
    totals : dict
        The running totals, changed in place.
    delta : dict
        Counts and per-command tables to add.
    """
    for name in LANE_FIELDS:                       # loop-ok: seven counters
        totals[name] += int(delta.get(name, 0))
    for table in ("device", "fallback"):           # loop-ok: two tables
        for cmd, n in delta.get(table, {}).items():  # loop-ok: the commands
            totals[table][cmd] = totals[table].get(cmd, 0) + int(n)


def _detail(delta):
    """One test's difference in a few words.

    Parameters
    ----------
    delta : dict
        A :func:`difference`.

    Returns
    -------
    str
        The lane's numbers that moved and the commands involved, or an
        empty string when nothing moved.
    """
    words = [f"{LABELS[name]} {delta[name]}" for name in LABELS if delta[name]]
    if delta["device"]:
        words.append("lane: " + _table(delta["device"]))
    if delta["fallback"]:
        words.append("host: " + _table(delta["fallback"]))
    return "; ".join(words)


def _table(counts):
    """A per-command table as ``cmd xN, ...``, or ``none``.

    Parameters
    ----------
    counts : dict
        Command to calls.

    Returns
    -------
    str
        The table, sorted by command.
    """
    return ", ".join(f"{cmd} x{n}" for cmd, n in sorted(counts.items())) or "none"


def _named(tr, title, tests):
    """Name every test of one class with its detail, one line each.

    Parameters
    ----------
    tr : _pytest.terminal.TerminalReporter
        Where to print.
    title : str
        The class.
    tests : dict
        Node id to detail.
    """
    if not tests:
        return
    tr.line(f"-- {title}: {len(tests)} tests --")
    for nodeid, detail in sorted(tests.items()):   # loop-ok: the class's tests
        tr.line(textwrap.fill(f"{nodeid}: {detail}", WIDTH, initial_indent="  ",
                              subsequent_indent="      "))


def _by_module(tr, title, tests):
    """Count one class's tests per module, on as few lines as fit.

    Parameters
    ----------
    tr : _pytest.terminal.TerminalReporter
        Where to print.
    title : str
        The class.
    tests : dict
        Node id to detail.
    """
    if not tests:
        return
    per_module = collections.Counter(nodeid.partition("::")[0] for nodeid in tests)
    text = ", ".join(f"{module.rsplit('/', 1)[-1]} {n}" for module, n in sorted(per_module.items()))
    tr.line(f"-- {title}: {len(tests)} tests, per module --")
    tr.line(textwrap.fill(text, WIDTH, initial_indent="  ", subsequent_indent="  "))
