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
"""Compare heap accounting, cgroup allowances and record exports to the Python API."""

import copy
import json
import multiprocessing
import os
import pickle
from time import perf_counter

import pytest

from davinci import _kernel, cmdscope, heap, host, machine
from _deliberate import forking


def outcome(call):
    try:
        return call()
    except Exception as exc:
        return type(exc), str(exc)


def filtered(data):
    return [d for d in data["devices"] if d["usable"]]


@pytest.mark.parametrize("devices", [
    [], [{"key": "one", "usable": True}],
    [{"key": "dup", "usable": "yes", "size": 2**31 - 1},
     {"key": "gap", "usable": [], "size": -2**31},
     {"key": "dup", "usable": 1, "size": 2**60 + 1}],
])
def test_record_exports(devices):
    record = {"extra": "μ", "devices": devices, "apis": ["α", "α"],
              "accelerators": list(reversed(devices)), "cpu": {"usable_threads": 3},
              "memory": {"usable_bytes": 2**60 + 1}, "threads": 2, "plan_bytes": 2**31,
              "gpu_on": False}
    text = json.dumps(record, ensure_ascii=False)
    data = json.loads(text)
    profile = machine.MachineProfile(text, "host")
    budget = machine.ResourceBudget(text, "first\nsecond")
    assert profile.json == text
    assert profile.log_line == "host" and budget.log_lines == "first\nsecond"
    assert repr(profile) == "MachineProfile('host')"
    assert repr(budget) == "ResourceBudget('second')"
    assert profile.devices == data["devices"] and profile.apis == data["apis"]
    assert profile.accelerators == data["accelerators"]
    assert profile.threads == data["cpu"]["usable_threads"]
    assert profile.usable_bytes == data["memory"]["usable_bytes"]
    assert (budget.threads, budget.plan_bytes, budget.gpu_on) == (2, 2**31, False)
    assert budget.usable_devices == filtered(data)
    for snapshot in (profile.data, budget.data):
        assert list(snapshot.items()) == list(data.items())


def test_user_exports_keep_duplicate_keys_and_aliases():
    text = '{"z":9,"devices":[],"devices":[{"usable":true}],"a":"\\u00e9"}'
    profile = machine.MachineProfile(text, "")
    budget = machine.ResourceBudget(text.encode("utf-16"), "a\nb")
    expected = json.loads(text)
    assert list(profile.data.items()) == list(expected.items())
    profile.devices.append("added")
    expected["devices"].append("added")
    assert profile.data == expected
    item = budget.usable_devices[0]
    item["usable"] = False
    assert budget.data["devices"][0] is item
    assert budget.usable_devices == []


@pytest.mark.parametrize("constructor", [machine.MachineProfile, machine.ResourceBudget])
@pytest.mark.parametrize("mode", ["shallow", "deep", "pickle"])
def test_record_copy_preserves_exported_slot_state(constructor, mode):
    text = '{"devices":[{"usable":true}],"warnings":[]}'
    record = constructor(text, "first\nsecond")
    record.data["extra"] = ["entry"]
    if constructor is machine.MachineProfile:
        record.json = "{}"
        record.log_line = "changed"
    else:
        record.log_lines = "x\ny"
    if mode == "shallow":
        clone = copy.copy(record)
    elif mode == "deep":
        clone = copy.deepcopy(record)
    else:
        clone = pickle.loads(pickle.dumps(record))
    assert type(clone) is constructor and clone is not record
    assert clone.data == record.data
    assert (clone.data is record.data) == (mode == "shallow")
    assert repr(clone) == repr(record)
    if constructor is machine.MachineProfile:
        assert clone.json == record.json and clone.log_line == record.log_line
    else:
        assert clone.log_lines == record.log_lines


@pytest.mark.parametrize("constructor", [machine.MachineProfile, machine.ResourceBudget])
@pytest.mark.parametrize("text", [b'{"bad": ]', "{}", None, [], b'\xffwrong'])
def test_manual_record_admission(constructor, text):
    assert outcome(lambda: constructor(text, "").data) == outcome(lambda: json.loads(text))


@pytest.mark.parametrize("text", ["{}", "null", "[]", '{"devices":null}',
                                  '{"devices":[{},null]}', '{"devices":[null,{}]}'])
def test_device_lookup_refusals(text):
    data = json.loads(text)
    profile = machine.MachineProfile(text, "")
    budget = machine.ResourceBudget(text, "")
    assert outcome(lambda: profile.devices) == outcome(lambda: data["devices"])
    assert outcome(lambda: profile.apis) == outcome(lambda: data["apis"])
    assert outcome(lambda: profile.accelerators) == outcome(lambda: data["accelerators"])
    assert outcome(lambda: budget.usable_devices) == outcome(lambda: filtered(data))


def heap_model(samples, baseline, calls):
    sizes = iter(samples)
    count = released = reads = 0
    results = []
    for short, floor in calls:
        amount = 0
        if not short:
            resident = next(sizes)
            reads += 1
            baseline = min(baseline, resident)
            if not resident - baseline < floor:
                baseline = next(sizes)
                reads += 1
                amount = max(0, resident - baseline)
                released += amount
                count += 1
        results.append((amount, baseline, reads, count, released))
    return results


def test_trim_sequence(monkeypatch):
    floor = 256 << 20
    samples = [9, floor + 9, 11, 5, 5, 7, 7, 4]
    calls = [(True, floor), (False, 10), (False, floor), (False, 1),
             (False, 0), (False, -1)]
    state = _kernel._HeapResources(samples=samples, baseline=12)
    monkeypatch.setattr(heap, "_heap", state)
    expected = heap_model(samples, 12, calls)
    for (short, limit), (amount, baseline, reads, trims, released) in zip(calls, expected):
        if limit == floor:
            value = heap.after_command(perf_counter() + (100 if short else -100))
        else:
            value = heap.release_freed_heap(floor=limit)
        assert value == amount
        assert (state.baseline, state.reads) == (baseline, reads)
        stats = heap.trim_stats()
        assert (stats["trims"], stats["released"]) == (trims, released)
        assert stats["seconds"] >= 0.0
        stats.clear()


def test_nested_command_trims_once(monkeypatch):
    floor = 256 << 20
    state = _kernel._HeapResources(samples=[floor, 0])
    monkeypatch.setattr(heap, "_heap", state)
    outer = cmdscope.enter()
    inner = cmdscope.enter()
    cmdscope.leave(inner - 100)
    assert state.reads == 0
    cmdscope.leave(outer - 100)
    assert heap.trim_stats()["released"] == floor and state.reads == 2


def _child_stats(sender):
    sender.send(heap.trim_stats())
    sender.close()


def test_fork_resets_child_counters(monkeypatch):
    state = _kernel._HeapResources(samples=[10, 3])
    monkeypatch.setattr(heap, "_heap", state)
    assert heap.release_freed_heap(floor=0) == 7
    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(target=_child_stats, args=(sender,))
    with forking():
        child.start()
    sender.close()
    try:
        assert receiver.poll(10)
        assert receiver.recv() == {"trims": 0, "released": 0, "seconds": 0.0}
    finally:
        receiver.close()
        child.join(timeout=5)
        if child.is_alive():
            child.kill()
            child.join()
    assert child.exitcode == 0 and heap.trim_stats()["released"] == 7


def host_model(root):
    free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    try:
        path = (root / "proc/self/cgroup").read_text().rsplit(":", 1)[-1].strip()
        base = root / ("sys/fs/cgroup" + path)
        ceiling = (base / "memory.max").read_text().strip()
        if ceiling != "max":
            current = int((base / "memory.current").read_text().strip())
            free = min(free, max(0, int(ceiling) - current))
    except OSError:
        pass
    return free


@pytest.mark.parametrize("ceiling,current", [
    ("0", "50"), (" +2_147_483_648 ", "2147483647"), ("123", "3"),
    ("-5", "-12"), (str(2**133 + 7), str(2**133 + 4)),
    (str(-(2**132)), str(-(2**132) - 1)), ("bad max", "bad current"),
    ("bad max", "9\r\nwrong"), ("bad max", "5")
])
def test_host_allowance(tmp_path, monkeypatch, ceiling, current):
    monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
    (tmp_path / "proc/self").mkdir(parents=True)
    (tmp_path / "proc/self/cgroup").write_text("3:cpu:/other\n0::/job\n")
    group = tmp_path / "sys/fs/cgroup/job"
    group.mkdir(parents=True)
    (group / "memory.max").write_text(ceiling)
    (group / "memory.current").write_text(current)
    assert outcome(host.host_free_bytes) == outcome(lambda: host_model(tmp_path))


@pytest.mark.parametrize("membership", [
    "0::/κ\u2003\n".encode(), b"0::/box\x00/sub\n", b"bad\xff\n0::/box\n"
])
def test_cgroup_membership_text_and_path_admission(tmp_path, monkeypatch, membership):
    monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
    proc = tmp_path / "proc/self"
    proc.mkdir(parents=True)
    (proc / "cgroup").write_bytes(membership)
    group = tmp_path / "sys/fs/cgroup/κ"
    group.mkdir(parents=True)
    (group / "memory.max").write_text("50")
    (group / "memory.current").write_text("11")
    assert outcome(host.host_free_bytes) == outcome(lambda: host_model(tmp_path))


@pytest.mark.parametrize("statm", [None, b"", b"0 0", b"unused 17\t1", b"0 bad", b"0 -2",
                                   b"0 9223372036854775809", b"0 -9223372036854775809"])
def test_heap_resident(tmp_path, monkeypatch, statm):
    monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
    path = tmp_path / "proc/self/statm"
    path.parent.mkdir(parents=True)
    if statm is not None:
        path.write_bytes(statm)
    try:
        expected = int(path.read_bytes().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (IndexError, ValueError, OSError):
        expected = 0
    assert heap.resident_bytes() == expected


def test_heap_refusals(monkeypatch):
    samples = [1, 1]
    state = _kernel._HeapResources(samples=samples)
    monkeypatch.setattr(heap, "_heap", state)
    assert outcome(lambda: heap.release_freed_heap("bad")) == outcome(lambda: 1 < "bad")
    assert outcome(lambda: heap.after_command("bad")) == outcome(lambda: perf_counter() - "bad")
