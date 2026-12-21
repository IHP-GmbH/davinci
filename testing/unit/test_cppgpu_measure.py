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
"""An automatic run measures a GPU it has no evidence for, once (``_cppgpu._measure_once``).

THE RULE (the owner's rulings 8 and 8b): the default run uses the OpenCL GPU
where it is MEASURED faster. The measured evidence is keyed by the engine
build, so a fresh build has none: the first automatic setup that finds none
on a machine with an OpenCL GPU measures it, in a child process (the caller
never opens the driver, so the table workers it forks later keep a working
lane), under a lock in the lane's cache folder (one measurement per run),
and remembers a measurement that left no evidence (no retry in every process).

Shown here on any machine: the native setup's reason names the case
(no evidence for this build, the cache off), and the policy around the
measurement, with the child and the machine probe replaced.
"""

import json
import os
import subprocess
import sys

import pytest

from davinci import _cppgpu, _kernel, _runcontext

#: An automatic setup in a fresh process: (ready, reason), with a private cache.
CHILD = r"""
import json, sys
from davinci import _kernel
ready, reason = _kernel.lane_configure(False, selector="", threads=1, deferred=True)
print(json.dumps({"ready": ready, "reason": reason}))
"""


def _automatic(cache):
    """The native automatic setup's answer in a fresh process.

    Parameters
    ----------
    cache : str
        ``DAVINCI_OPENCL_CACHE`` for the child (``""``: the cache off).

    Returns
    -------
    dict
        ``{"ready", "reason"}``.
    """
    env = dict(os.environ, DAVINCI_OPENCL_CACHE=cache)
    done = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True,
                          text=True, timeout=300, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_build_never_measured_says_so(tmp_path):
    """An empty cache: both operations name the missing evidence, and no driver opens."""
    got = _automatic(str(tmp_path / "opencl"))
    assert not got["ready"]
    assert got["reason"].count(_cppgpu.NO_DEVICE_EVIDENCE) == 2, got["reason"]


def test_the_cache_off_is_not_missing_evidence(tmp_path):
    """``DAVINCI_OPENCL_CACHE=""``: nothing can be measured into it, so nothing is asked."""
    got = _automatic("")
    assert not got["ready"]
    assert _cppgpu.NO_DEVICE_EVIDENCE not in got["reason"], got["reason"]
    assert "device evidence unavailable" in got["reason"], got["reason"]


@pytest.fixture()
def policy(monkeypatch, tmp_path):
    """The setup policy with the native lane, the probe and the child replaced.

    Yields
    ------
    dict
        ``configure``: the answers ``lane_configure`` gives in turn (the last
        repeats); ``calls``: what it was asked; ``measured``: the children run;
        ``gpu``: what the machine probe says; ``cache``: the lane's cache folder.
    """
    state = {"configure": [(False, "space: cpu; " + _cppgpu.NO_DEVICE_EVIDENCE)],
             "calls": [], "measured": [], "gpu": True, "cache": tmp_path / "opencl"}

    def configure(allow, *, selector, threads, deferred):
        state["calls"].append((allow, selector, threads, deferred))
        answers = state["configure"]
        return answers.pop(0) if len(answers) > 1 else answers[0]

    monkeypatch.setenv("DAVINCI_OPENCL_CACHE", str(state["cache"]))
    for name in ("DAVINCI_OPENCL_DEVICE", "DAVINCI_OPENCL_ANY_DEVICE",   # loop-ok: fixed
                 "DAVINCI_OPENCL_RECALIBRATE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_kernel, "lane_configure", configure)
    monkeypatch.setattr(_kernel, "lane_choice", lambda: "space: cpu\nnets: cpu\n")
    monkeypatch.setattr(_runcontext, "resolve_threads", lambda: 3)
    monkeypatch.setattr(_cppgpu, "_machine_has_gpu", lambda: state["gpu"])
    monkeypatch.setattr(_cppgpu, "_run_measurement",
                        lambda selector, threads: state["measured"].append((selector, threads)))
    yield state


def test_missing_evidence_is_measured_once_then_read(policy):
    """No evidence and a GPU: one child measures; the setup reads the evidence it left."""
    policy["configure"] = [(False, "space: cpu; " + _cppgpu.NO_DEVICE_EVIDENCE),
                           (False, "space: cpu; " + _cppgpu.NO_DEVICE_EVIDENCE),
                           (True, "space: cached device costs")]
    _cppgpu._set_up_lane()
    assert policy["measured"] == [(None, 3)]
    # the first answer, again under the lock, and after the child: all automatic
    assert policy["calls"] == [(False, None, 3, True)] * 3
    assert not list(policy["cache"].glob("lane-measure-failed-*"))


def test_evidence_found_under_the_lock_is_not_measured_again(policy):
    """Another worker measured while this one waited: it reads, it does not measure."""
    policy["configure"] = [(False, "space: cpu; " + _cppgpu.NO_DEVICE_EVIDENCE),
                           (True, "space: cached device costs")]
    _cppgpu._set_up_lane()
    assert policy["measured"] == [] and len(policy["calls"]) == 2


@pytest.mark.parametrize("reason", ["space: cpu; no eligible device evidence (no exact device, or none selected)",
                                    "space: cpu; device evidence unavailable: no cache directory",
                                    "space: cpu; measured savings have not repaid device start-up"])
def test_other_reasons_are_not_measured(policy, reason):
    """Evidence that says CPU, or a cache that cannot hold any, asks for no measurement."""
    policy["configure"] = [(False, reason)]
    _cppgpu._set_up_lane()
    assert policy["measured"] == [] and len(policy["calls"]) == 1


def test_no_gpu_no_measurement(policy):
    """A machine whose probe lists no OpenCL GPU: nothing to measure."""
    policy["gpu"] = False
    _cppgpu._set_up_lane()
    assert policy["measured"] == [] and len(policy["calls"]) == 1


def test_a_failed_measurement_is_remembered(policy, monkeypatch):
    """No evidence after the child: a marker for this build, and no second child in another process."""
    _cppgpu._set_up_lane()
    assert len(policy["measured"]) == 1
    assert len(list(policy["cache"].glob("lane-measure-failed-*"))) == 1
    monkeypatch.setattr(_cppgpu, "_POLICY", _kernel._LanePolicy())  # another process's first setup
    _cppgpu._set_up_lane()
    assert len(policy["measured"]) == 1


@pytest.mark.parametrize("name", ["DAVINCI_OPENCL_ANY_DEVICE", "DAVINCI_OPENCL_RECALIBRATE"])
def test_an_explicit_setup_is_not_automatic(policy, monkeypatch, name):
    """``ANY_DEVICE`` / ``RECALIBRATE`` configure explicitly (they calibrate themselves)."""
    monkeypatch.setenv(name, "1")
    _cppgpu._set_up_lane()
    assert policy["measured"] == [] and len(policy["calls"]) == 1
    assert policy["calls"][0][3] is False


def test_the_cache_folder_is_the_lanes(monkeypatch, tmp_path):
    """The folder the lock and the marker live in is the one the C++ lane caches in."""
    monkeypatch.setenv("DAVINCI_OPENCL_CACHE", str(tmp_path))
    assert _cppgpu._lane_cache_folder() == str(tmp_path)
    monkeypatch.delenv("DAVINCI_OPENCL_CACHE")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert _cppgpu._lane_cache_folder() == str(tmp_path / "xdg" / "davinci" / "opencl")
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert _cppgpu._lane_cache_folder() == str(tmp_path / "home" / ".cache" / "davinci" / "opencl")
