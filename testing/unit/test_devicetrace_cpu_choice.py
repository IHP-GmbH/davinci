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
"""The device trace's classes, proven on the host.

The trace itself only runs in a ``--device=gpu`` run, so its decisions are
tested here directly, on readings built by hand: a test whose call the
lane answered is LANE; a whole check handed back is DECLINED; a call the
route answered on the host by its rule (a measured or a scoped choice) is
HOST CHOICE and is reported, not failed; nothing asked of the device is
HOST; a rejected device answer FAILS the test. The trace hands a test's own
outcome through untouched, and a parallel run's workers merge into one
summary.
"""

import json

import pytest

import _devicetrace


def _reading(**counts):
    """One hand-built reading of the counters.

    Parameters
    ----------
    **counts
        Lane counters by the trace's names, and ``device`` / ``fallback``
        per-command tables.

    Returns
    -------
    dict
        A complete reading, zeros where not given.
    """
    reading = {name: 0 for name in _devicetrace.LANE_FIELDS}
    reading.update(device={}, fallback={})
    reading.update(counts)
    return reading


class _Readings:
    """A stand-in for :class:`_devicetrace.Readings` that replays given readings.

    Attributes
    ----------
    queue : list of dict
        The readings still to hand out, in order.
    """

    def __init__(self, *readings):
        """Keep the readings.

        Parameters
        ----------
        *readings : dict
            What successive :meth:`read` calls answer.
        """
        self.queue = list(readings)

    def read(self):
        """The next reading.

        Returns
        -------
        dict
            A reading.
        """
        return self.queue.pop(0)


class _Item:
    """A test item with a node id.

    Attributes
    ----------
    nodeid : str
        The id the trace files the test under.
    """

    def __init__(self, nodeid):
        """Keep the node id.

        Parameters
        ----------
        nodeid : str
            The id.
        """
        self.nodeid = nodeid


class _Config:
    """The two options the trace reads, as a pytest config answers them.

    Attributes
    ----------
    json_path : str or None
        ``--device-trace-json``.
    """

    def __init__(self, json_path=None):
        """Keep the trace's JSON path.

        Parameters
        ----------
        json_path : str or None
            Where the summary's JSON goes.
        """
        self.json_path = json_path

    def getoption(self, name):
        """Answer the trace's two options.

        Parameters
        ----------
        name : str
            The option.

        Returns
        -------
        str or None
            ``gpu`` for ``--device``, the JSON path for ``--device-trace-json``.
        """
        return {"--device": "gpu", "--device-trace-json": self.json_path}[name]


def _trace(*readings, json_path=None):
    """A tracer over hand-built readings.

    Parameters
    ----------
    *readings : dict
        The readings it will take, in order.
    json_path : str, optional
        ``--device-trace-json``.

    Returns
    -------
    _devicetrace.DeviceTrace
        The tracer.
    """
    trace = _devicetrace.DeviceTrace.__new__(_devicetrace.DeviceTrace)
    trace.config = _Config(json_path)
    trace.json_path = json_path
    trace.readings = _Readings(*readings)
    trace.tests = {name: {} for name in _devicetrace.CLASSES}
    trace.totals = {name: 0 for name in _devicetrace.LANE_FIELDS}
    trace.totals.update(device={}, fallback={})
    trace.devices = set()
    trace.session_start = None
    return trace


def _call_phase(trace, nodeid, outcome):
    """Drive the trace's call-phase wrapper as pytest does.

    Parameters
    ----------
    trace : _devicetrace.DeviceTrace
        The tracer.
    nodeid : str
        The test's id.
    outcome : object or BaseException
        What the test's call returned, or the exception it raised.

    Returns
    -------
    object
        What the wrapper hands on.
    """
    phase = trace.pytest_runtest_call(_Item(nodeid))
    next(phase)
    try:
        if isinstance(outcome, BaseException):
            phase.throw(outcome)
        else:
            phase.send(outcome)
    except StopIteration as done:
        return done.value
    raise AssertionError("the wrapper yielded twice")


@pytest.mark.parametrize("after, kind", [
    (_reading(lane_calls=1, device={"space": 1}), "lane"),
    (_reading(net_joins=2, device={"nets": 1}), "lane"),
    (_reading(declined=1, fallback={"space": 1}), "declined"),
    (_reading(fallback={"separation": 1}), "host_choice"),
    (_reading(), "host"),
], ids=["lane", "nets", "declined", "host-choice", "host"])
def test_each_class(after, kind):
    trace = _trace(_reading(), after)
    assert _call_phase(trace, "t::a", "passed") == "passed"
    assert list(trace.tests[kind]) == ["t::a"]
    assert sum(len(tests) for tests in trace.tests.values()) == 1


def test_host_work_by_choice_is_reported_not_failed():
    """The engine's rule kept a call asked of the device on the host: named, passed."""
    trace = _trace(_reading(fallback={"space": 3}), _reading(fallback={"space": 5}))
    assert _call_phase(trace, "t::b", "passed") == "passed"
    assert trace.tests["host_choice"] == {"t::b": "host: space x2"}


def test_a_rejected_answer_fails_the_test():
    trace = _trace(_reading(), _reading(lane_calls=1, rejected_answers=1))
    with pytest.raises(AssertionError, match="failed the host's validation"):
        _call_phase(trace, "t::c", "passed")
    assert list(trace.tests["rejected"]) == ["t::c"]


def test_the_trace_passes_a_tests_own_outcome_through():
    """A passing call passes; a failing one fails with its own error."""
    trace = _trace(_reading(), _reading(), _reading(), _reading())
    assert _call_phase(trace, "t::d", "passed") == "passed"
    with pytest.raises(ValueError, match="its own"):
        _call_phase(trace, "t::e", ValueError("its own"))
    assert sorted(trace.tests["host"]) == ["t::d", "t::e"]


def test_a_counter_that_falls_back_is_not_negative():
    """A test that resets a table (a fresh Counter) cannot make the trace count backwards."""
    delta = _devicetrace.difference(_reading(fallback={}), _reading(fallback={"space": 4}))
    assert delta["fallback"] == {} and _devicetrace.classify(delta) == "host"


def test_workers_merge_into_one_summary(tmp_path):
    """A parallel run: each worker's tallies and totals add up in the controller."""
    controller = _trace(json_path=str(tmp_path / "trace.json"))
    for nodeid, lane in (("w0::a", 2), ("w1::b", 3)):     # loop-ok: two workers
        worker = _trace()
        worker.tests["lane"][nodeid] = f"lane calls {lane}"
        _devicetrace._add_totals(worker.totals, _reading(lane_calls=lane, device={"space": lane}))
        worker.devices.add("GPU (gpu, 1 units)")

        class _Node:
            workeroutput = {_devicetrace.WORKER_KEY: json.dumps(worker.as_dict())}

        controller.pytest_testnodedown(_Node(), None)
    data = controller.as_dict()
    assert data["counts"]["lane"] == 2
    assert data["totals"]["lane_calls"] == 5 and data["totals"]["device"] == {"space": 5}
    assert data["devices"] == ["GPU (gpu, 1 units)"]
