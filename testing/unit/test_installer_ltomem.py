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
"""installer/ltomem.py: the tuned build's LTO jobs from this machine's measured memory.

No compiler runs here: each test gives the module a record (as a tuned
build measured it) and the memory and CPUs of the moment, and pins the
decision -- or a fake /proc for what it reads of the machine.
"""
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALLER = os.path.join(os.path.dirname(os.path.dirname(HERE)), "installer")
GIB = 2 ** 30


def _load():
    """Import installer/ltomem.py by path (the installer is not a package)."""
    spec = importlib.util.spec_from_file_location("ltomem", os.path.join(INSTALLER, "ltomem.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ltomem = _load()


def _record(whole_gib, job_gib, compiler="g++ (GCC) 15.2.0"):
    """A record as a tuned build's measurement writes it."""
    return {"compiler": compiler, "measured": "2026-12-01 18:30",
            "wpa_peak_bytes": int(whole_gib * GIB), "wpa_concurrent_peak_bytes": int(whole_gib * GIB),
            "ltrans_job_peak_bytes": int(job_gib * GIB), "ltrans_processes": 40,
            "ltrans_at_once_peak": 30, "jobs_per_link_used": 30}


def test_without_a_record_the_first_tuned_build_takes_every_usable_cpu():
    """No measurement yet: every usable CPU, and that build is the one measured."""
    jobs, why = ltomem.plan_jobs(None, 30, 200 * GIB)
    assert jobs == 30 and "measured" in why


def test_the_jobs_follow_the_measured_memory_and_the_memory_available_now():
    """(available - whole-program steps) / one job, at most every usable CPU, at least one."""
    record = _record(whole_gib=6.0, job_gib=2.0)
    assert ltomem.plan_jobs(record, 30, 200 * GIB)[0] == 30        # memory carries all the CPUs
    assert ltomem.plan_jobs(record, 30, 26 * GIB)[0] == 10         # (26 - 6) / 2
    assert ltomem.plan_jobs(record, 30, 7 * GIB)[0] == 1           # never fewer than one
    assert ltomem.plan_jobs(record, 30, None)[0] == 30             # memory unreadable


def test_a_record_of_another_compiler_is_not_used(tmp_path):
    """The measurement belongs to the compiler (and version) that made it."""
    path = tmp_path / "lto-memory.json"
    path.write_text(json.dumps(_record(4.0, 1.0)))
    assert ltomem.read_record(str(path), "g++ (GCC) 15.2.0") is not None
    assert ltomem.read_record(str(path), "g++ (GCC) 14.3.0") is None
    assert ltomem.read_record(str(tmp_path / "absent.json"), "g++ (GCC) 15.2.0") is None
    path.write_text("not json")
    assert ltomem.read_record(str(path), "g++ (GCC) 15.2.0") is None


def test_the_available_memory_honours_a_cgroup_limit(tmp_path):
    """MemAvailable, or less where the cgroup's limit leaves less."""
    (tmp_path / "proc" / "self").mkdir(parents=True)
    (tmp_path / "proc" / "meminfo").write_text("MemTotal: 268435456 kB\nMemAvailable: 209715200 kB\n")
    (tmp_path / "proc" / "self" / "cgroup").write_text("0::/user.slice/build.scope\n")
    group = tmp_path / "sys" / "fs" / "cgroup" / "user.slice" / "build.scope"
    group.mkdir(parents=True)
    (group / "memory.max").write_text(str(100 * GIB))
    (group / "memory.current").write_text(str(10 * GIB))
    assert ltomem.available_bytes(str(tmp_path)) == 90 * GIB
    (group / "memory.max").write_text("max")
    assert ltomem.available_bytes(str(tmp_path)) == 200 * GIB


def test_the_record_reads_in_one_line():
    """show: the measurement, or that there is none yet."""
    assert "no measurement" in ltomem.show_line(None)
    line = ltomem.show_line(_record(6.0, 2.0))
    assert "6.00 GiB" in line and "2.00 GiB" in line and "30 per link" in line
