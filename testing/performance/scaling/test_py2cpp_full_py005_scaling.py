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
"""The timing guards of ``testing/unit/test_py2cpp_full_py005.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import json
import os
import sys

import pytest
from davinci import _kernel, machine, placement
from davinci.settings import settings

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py005 as unit  # noqa: E402

_write_memory = unit._write_memory
cpu_settings = unit.cpu_settings
fixture_profile = unit.fixture_profile
outcome = unit.outcome


def test_budget_and_switch_scaling():
    profile = fixture_profile()

    def prepare(count):
        selectors = ["unknown" + str(i) for i in range(count)]
        text = json.dumps({"warnings": selectors})

        def plan():
            machine.ResourceBudget(text, "").warnings
            return machine.resources(profile, gpu_devices=selectors).warnings

        return plan

    assert_scaling(prepare, 150)


@pytest.mark.parametrize("routable", [False, True])
def test_router_budget_and_device_export_scaling(tmp_path, monkeypatch, routable):
    monkeypatch.setattr(settings, "machine_probe", "cached")
    monkeypatch.setattr(settings, "gpu", "auto")
    key, view = "uuid:δ", "opencl:0:0"

    def prepare(count):
        data = json.loads(fixture_profile(tmp_path / "profile.json").json)
        data.update(accelerators_probed=True, accelerators=[
            {"api": "opencl", "id": view, "physical": key, "int64_ok": True}])
        data["devices"] = [{"key": key, "kind": "dgpu", "views": [view] if routable else []}
                           for _ in range(count)]
        profile = machine.MachineProfile(json.dumps(data), "")
        refusal = (ValueError, "calibration scale must be finite and in (0,1]")

        def plan():
            budget = machine.resources(profile)
            assert [d["key"] for d in budget.usable_devices] == ([key] * count if routable else [])
            assert outcome(lambda: machine.math_router(profile, calibrate=False, scale=2.0)) == refusal

        return plan

    assert_scaling(prepare, 100)


def test_live_probe_box_and_headroom_scaling(tmp_path, monkeypatch):
    monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
    monkeypatch.setattr(settings, "max_memory_gb", 1)
    _write_memory(tmp_path, 500)
    self_dir = tmp_path / "proc/self"
    (self_dir / "cgroup").write_text("0::/test")
    (self_dir / "statm").write_text("8 4")
    group = tmp_path / "sys/fs/cgroup/test"
    group.mkdir(parents=True)
    (group / "memory.max").write_text("200")
    options = dict(calibrate=False, fs_root=str(tmp_path), affinity_override=2)
    machine.probe(**options)

    def prepare(count):
        (tmp_path / "proc/meminfo").write_text("Unused: 1 kB\n" * count
                                               + "MemTotal: 4096 kB\nMemAvailable: 500 kB\n")
        (self_dir / "statm").write_text("8" + " " * count + "4")
        (group / "memory.max").write_text(" " * count + "200")

        def measure():
            machine.probe(**options)
            placement._memory_box_bytes()
            settings.memory_headroom()

        return measure

    assert_scaling(prepare, 1000)
