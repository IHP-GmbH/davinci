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
"""The timing guards of ``testing/unit/test_py2cpp_full_py014.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _cppgpu, _kernel, machine

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py014 as unit  # noqa: E402

box = unit.box
cpu = unit.cpu
machine_profile = unit.machine_profile
operand_model = unit.operand_model
probe_model = unit.probe_model
pytestmark = unit.pytestmark
selector_model = unit.selector_model


@pytest.mark.parametrize("operation", ["operand", "selector"])
def test_linear_selector_and_operand_counts(operation):
    def prepare(n):
        if operation == "operand":
            x, y = np.asarray(box(0, 0, 8, 8), np.int32).T
            x = (11 * np.arange(n, dtype=np.int32)[:, None] + x).ravel()
            region = _kernel.Region.from_rings(0, x, np.tile(y, n), np.full(n, 4, np.uint32), merge=False)
            assert _cppgpu.operand_edges(region, region) == operand_model(region, region) == 8 * n
            return lambda: _cppgpu.operand_edges(region, region)
        devices = ("OPENCL:1.0", "4:7", "grid") * n
        assert _cppgpu._lane_selector(devices) == selector_model(devices, lambda word: [])
        return lambda: _cppgpu._lane_selector(devices)

    assert_scaling(prepare, 512)


def test_linear_selected_pci_key_export(monkeypatch):
    resources = machine.resources

    def prepare(n):
        budget = resources(machine_profile(n), gpu="on", gpu_devices=("compute",))
        monkeypatch.setattr(machine, "resources", lambda **options: budget)
        actual = _cppgpu._probe_keys("compute")
        assert len(actual) == n and actual == probe_model("compute")
        return lambda: _cppgpu._probe_keys("compute")

    assert_scaling(prepare, 64)
