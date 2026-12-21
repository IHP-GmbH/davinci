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
"""The timing guards of ``testing/unit/test_py2cpp_full_py004.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file.
"""

import json

from davinci import _kernel, heap, host, machine

from test_py2cpp_full_scaling import assert_scaling

#: A start time far in the future: the command counts as a short one (no trim), and no clock is read here.
FUTURE = 1e18


def test_record_and_heap_scaling(tmp_path, monkeypatch):
    def prepare(count):
        devices = [{"usable": bool(i % 2), "key": str(i)} for i in range(count)]
        text = json.dumps({"devices": devices, "accelerators": devices, "apis": []})

        def export():
            profile = machine.MachineProfile(text, "")
            budget = machine.ResourceBudget(text, "")
            return profile.devices, profile.accelerators, profile.apis, budget.usable_devices

        return export

    assert_scaling(prepare, 200)
    monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
    monkeypatch.setattr(heap, "_heap", _kernel._HeapResources())
    proc = tmp_path / "proc/self"
    proc.mkdir(parents=True)
    (proc / "statm").write_text("0 17")
    (proc / "cgroup").write_text("0::/box")
    group = tmp_path / "sys/fs/cgroup/box"
    group.mkdir(parents=True)
    (group / "memory.max").write_text("30")
    (group / "memory.current").write_text("25")

    def command():
        heap.resident_bytes()
        host.host_free_bytes()
        heap.release_freed_heap(2**60)
        heap.after_command(FUTURE)

    def commands(n):
        def run():
            for _ in range(n):
                command()
        return run

    assert_scaling(commands, 80)
