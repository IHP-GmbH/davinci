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
"""A deck run plans itself from the machine (``davinci.machine.plan_run``).

THE RULE (``machine::plan_run``, ``src/kernel/machine/resources.hpp``): as
many rule tables at once as the run has usable threads -- never more than
it has tables, nor than its memory holds at 256 MiB each, at least one --
the run's threads (the ceiling a deck's scheduler shares out) and their
even share per table, the whole plan memory (measured free
memory or the cgroup limit, the reserve kept) for the tables' admission,
which starts a table only while the measured peaks fit, and the GPU held
by every table worker at once, its memory shared (the lane's slots); an NPU is reported, never computed on.

Shown on the owner's four machines, through the rule's own facts: the CPU
server (48 threads, 62 GiB), a GPU server (24 threads, 258 GiB, one GPU),
a laptop (24 cores, 30 GiB, an RTX 5070 and an NPU) and a cgroup-capped run;
then on this machine through its probe and budget.
"""

import pytest

from davinci import _kernel, machine

GIB = 1 << 30


def _plan(threads, cores, plan_gib, tables, gpu=("", "", 0, 0), npus=()):
    """The rule's plan of explicit facts.

    Returns
    -------
    dict
        The plan, as ``machine.plan_run`` answers it.
    """
    name, route, gpu_gib, units = gpu
    return _kernel._run_plan_of_facts(threads, cores, int(plan_gib * GIB), name, route, int(gpu_gib * GIB),
                                      units, list(npus), tables)


@pytest.mark.parametrize("tables, at_once, each", [(0, 48, 1), (120, 48, 1), (40, 40, 1), (10, 10, 4), (1, 1, 48)])
def test_the_cpu_server_runs_as_many_tables_as_threads(tables, at_once, each):
    """48 threads, 58 GiB to plan: every table at once up to 48, the threads shared."""
    plan = _plan(48, 24, 58, tables)
    assert (plan["tables"], plan["threads_per_table"]) == (at_once, each)
    assert plan["threads"] == 48  # the whole ceiling, whatever the tables' even share leaves over
    assert plan["memory_bytes"] == 58 * GIB
    assert plan["gpu"] == "" and plan["gpu_processes"] == 0 and plan["npus"] == []
    assert plan["line"].startswith(f"[PLAN] tables={at_once} threads_per_table={each} (of 48 threads, 24 cores)")
    assert "gpu=none npu=none" in plan["line"]


def test_the_gpu_server_plans_its_gpu_for_every_worker():
    """24 threads, 250 GiB, a GPU through route 3: 24 tables, the GPU shared by all of them."""
    plan = _plan(24, 24, 250, 60, gpu=("NVIDIA Test GPU", "cuda-uvm:pci:0000:e1:00.0", 104.8, 132))
    assert (plan["tables"], plan["threads_per_table"]) == (24, 1)
    assert plan["gpu"] == "NVIDIA Test GPU" and plan["gpu_route"] == "cuda-uvm:pci:0000:e1:00.0"
    assert plan["gpu_bytes"] == int(104.8 * GIB) and plan["gpu_compute_units"] == 132
    assert plan["gpu_processes"] == 24
    assert "gpu=NVIDIA Test GPU via cuda-uvm:pci:0000:e1:00.0" in plan["line"]
    assert "132 compute units; shared by the table workers" in plan["line"]


def test_the_laptop_reports_its_npu_and_computes_on_its_gpu():
    """24 cores, 26 GiB to plan, an RTX 5070 and an NPU: the NPU named, never planned on."""
    plan = _plan(24, 24, 26, 30, gpu=("NVIDIA GeForce RTX 5070 Laptop GPU", "opencl:0:0", 6, 36),
                 npus=("Intel AI Boost",))
    assert (plan["tables"], plan["threads_per_table"]) == (24, 1)
    assert plan["gpu_processes"] == 24 and plan["npus"] == ["Intel AI Boost"]
    assert plan["line"].endswith("npu=Intel AI Boost (reported; no compute path)")


@pytest.mark.parametrize("plan_mib, at_once", [(4096, 4), (768, 3), (300, 1), (100, 1)])
def test_a_capped_run_never_plans_more_tables_than_its_memory_holds(plan_mib, at_once):
    """A cgroup of 4 CPUs: 4 tables while the memory holds 256 MiB each, fewer below, never none."""
    plan = _plan(4, 2, plan_mib / 1024, 12)
    assert plan["tables"] == at_once
    assert plan["threads"] == 4
    assert plan["threads_per_table"] == 4 // at_once
    assert plan["memory_bytes"] == plan_mib << 20


def test_this_machine_plans_from_its_probe_and_budget():
    """The probe and the budget read into the rule: within the budget's threads and memory."""
    profile = machine.probe(accelerators=False)  # one reading for both: memory is measured live
    budget = machine.resources(profile, gpu="off")
    plan = machine.plan_run(7, profile, gpu="off")
    threads = budget.threads
    assert 1 <= plan["tables"] <= min(7, threads)
    assert plan["threads"] == threads
    assert plan["threads_per_table"] == max(threads // plan["tables"], 1)
    assert plan["memory_bytes"] == budget.plan_bytes
    assert plan["gpu"] == "" and plan["gpu_processes"] == 0
    assert plan["line"].startswith("[PLAN] tables=")
    with pytest.raises(ValueError):
        machine.plan_run(3, gpu="sometimes")
