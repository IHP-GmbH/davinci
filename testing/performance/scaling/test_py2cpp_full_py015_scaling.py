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
"""The timing guards of ``testing/unit/test_py2cpp_full_py015.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _cppgpu as gpu
from davinci import _kernel, cpproute, host

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py015 as unit  # noqa: E402

box = unit.box
cpu_policy = unit.cpu_policy
plan = unit.plan
region = unit.region


def test_scaling_of_sparse_pair_output(monkeypatch):
    monkeypatch.setattr(gpu, "lane_ready", lambda op: True)
    monkeypatch.setattr(gpu, "_budget_bytes", lambda: 1)
    opts = plan()

    def prepare(n):
        rings = [box(i * 100 + shift, 0) for i in range(n) for shift in (0, 14)]
        subject = region(rings, np.int32, np.int32)

        def check():
            return gpu._route_device_pairs("space", opts, subject, None, False)

        assert check().size == n
        return check

    assert_scaling(prepare, 64)


def _not_ready(op=None):
    """No lane in this process, whatever the machine."""
    return False


def test_scaling_of_scalar_requests_and_snapshot(monkeypatch):
    """The counted DECLINE path: ``device_pairs`` with no receiver can only be declined.

    The lane is made not ready, as the unit file's tests make it: on a machine whose lane is
    eligible (a GPU with cached measurements, or a lane a test configured in this process) the
    admission would otherwise hand the call to the lane and read the receiver it was not given.
    """
    monkeypatch.setattr(host, "host_free_bytes", lambda: 1 << 28)
    monkeypatch.setattr(gpu, "lane_ready", _not_ready)

    def commands(n):
        with monkeypatch.context() as fresh:
            fresh.setattr(gpu, "_POLICY", _kernel._LanePolicy())
            for i in range(n):
                gpu.note_nets({"device_joins": 1})
                cpproute._on_route_host(gpu._budget_bytes, (), {})
                gpu.device_pairs(str(i), None, None, True, False)
            return gpu.fallback_counts()

    assert_scaling(lambda n: lambda: commands(n), 128)
