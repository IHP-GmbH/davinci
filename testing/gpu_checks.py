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
"""The two GPU checks: ``gpuprobe`` and ``unitsgpu-full``, on a machine with a GPU.

Run from the repository root, with the interpreter the engine is built for::

    python -m testing.gpu_checks                  # both checks
    python -m testing.gpu_checks gpuprobe         # the probe alone
    python -m testing.gpu_checks unitsgpu-full --log-dir /tmp/gpu-logs

THE TWO CHECKS
--------------
``gpuprobe``
    One test, ``testing/gpu/test_device_probe.py``, run alone and first: the
    engine's OpenCL lane is set up on the GPU and asked to do one distance
    check end to end -- the edges uploaded, the kernels run, the rows read
    back -- and its rows must be the CPU kernels' rows. A failed probe means
    the GPU is not working; then no device test runs, because thousands of
    failures against a broken device say nothing about the engine.
``unitsgpu-full``
    The whole suite on the GPU: ``testing/unit``, ``testing/tools`` and
    ``testing/gpu`` with ``--device=gpu -n auto``. Every test is traced for
    the work the lane took (``testing/_devicetrace.py``); the trace's totals
    -- lane calls, declined calls, rejected answers -- are printed in the
    summary below. A rejected answer (a device answer that failed the host's
    validation) fails the test it happened in.

Each check runs in its own process group under a wall-clock cap and a
memory cap (the proportional set size of the whole group -- a page the
workers share counted once -- sampled three times a second); a breach kills
the whole group. Each check's output goes to its
own log under ``--log-dir``.

THE VERDICTS. ``PASS``, ``FAIL`` or ``SKIP``, one line per check, and the
exit status: 0 when every check ran and passed, 1 when one failed, 3 when
none failed but one did not run. A machine with no OpenCL GPU gets
``SKIP`` with the reason, never a silent pass.

THE ROUTE. ``--route`` names the compute route the checks reach the GPU
by, as ``DAVINCI_GPU_ROUTE`` takes it: ``opencl`` (the default), ``cuda``
or ``cuda-uvm`` -- so the whole suite can run on each route the card
offers -- or a device-work name (``relations``, ``clusters``, ...), which
names that work for the lane while every route stays offered: the
``profile`` check with ``--route relations`` measures a deck run with the
relations between layers with holes on the device.

NOT PART OF CI. A hosted runner has no GPU; these checks are run by hand on
a machine that has one. Plain ``pytest`` does not collect this file (it is
not a ``test_*.py`` module).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

#: The repository root: the folder above ``testing/``.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The checks, in the order they run.
CHECKS = ("gpuprobe", "unitsgpu-full")

#: Checks run only when named: ``routes`` measures every compute route the
#: machine offers on the lane's calibration workloads, in a fresh cache, and
#: prints the lane's choice report (per operation, each route's seconds
#: against the CPU kernels', and which one "auto" takes); ``merges`` times the
#: span merge with the merges' device work (box clusters, Manhattan union)
#: named and not, on scenes built to favour the device, and checks the
#: answers are the CPU's; ``distance`` times the two-layer distance checks
#: on the CPU kernels and on the lane, and checks the rows are the CPU's
#: byte for byte; ``nets`` does the same for the connectivity family: the
#: net-constrained checks (props_eq / props_ne) and the net extraction;
#: ``profile`` runs a rule deck on a design (``--deck``, ``--design``) with
#: the gpu switch off and then automatic, and prints the per-command time
#: profile of both runs with the lane's share (``DAVINCI_COMMAND_PROFILE``).
EXTRA_CHECKS = ("routes", "merges", "distance", "nets", "profile")

#: The distance check's child: two-layer checks on three scenes -- a million vias on plates
#: (enclosing), interleaved lines of two layers (separation), two layers of random boxes
#: (separation, overlap) -- and own-polygon checks on two -- 1.2 million random boxes merged
#: (width), 2,000 combs of 500 teeth (width, notch) -- each on the CPU kernels and on the lane
#: (best of two each), the rows compared as bytes, order included.
DISTANCE = r"""
import os
import time
import numpy as np
from davinci import _kernel
from davinci._runcontext import resolve_threads

ready, reason = _kernel.lane_configure(False, selector="", threads=resolve_threads(), deferred=False)
print("distance: space lane", _kernel.lane_device("space"), flush=True)
rng = np.random.default_rng(11)


def region(key, x0, y0, x1, y1):
    xs = np.stack([x0, x0, x1, x1], axis=1).ravel().astype(np.int32)  # clockwise from lower left
    ys = np.stack([y0, y1, y1, y0], axis=1).ravel().astype(np.int32)
    return _kernel.Region.from_spans(key, xs, ys, np.full(len(x0), 4, dtype=np.int64))


def vias(side):
    k = np.arange(side * side)
    x0, y0 = (k % side) * 400, (k // side) * 400
    shift = rng.integers(0, 3, k.size) * 10  # some vias sit 10 or 20 dbu nearer their plate's left edge
    plates = region(9 << 16, x0, y0, x0 + 300, y0 + 300)
    cuts = region(10 << 16, x0 + 100 - shift, y0 + 100, x0 + 200 - shift, y0 + 200)
    return plates, cuts


def lines(count, length):
    k = np.arange(count)
    y0 = k * 300
    jog = rng.integers(0, 4, count) * 15
    a = region(11 << 16, np.zeros(count, np.int64), y0, np.full(count, length), y0 + 100 + jog)
    b = region(12 << 16, np.full(count, 50), y0 + 160, np.full(count, length - 50), y0 + 260)
    return a, b


def boxes(n, span, key):
    x0, y0 = rng.integers(0, span, n), rng.integers(0, span, n)
    return region(key, x0, y0, x0 + rng.integers(20, 400, n), y0 + rng.integers(20, 400, n))


def combs(count, teeth):
    # one polygon per comb once merged: a spine under teeth of varied width and gap
    width = rng.integers(80, 400, (count, teeth))
    pitch = width + rng.integers(60, 400, (count, teeth))
    left = np.cumsum(pitch, axis=1) - pitch  # each comb's teeth from x = 0
    base = np.arange(count)[:, None] * 8000  # each comb 8000 dbu above the one before
    top = base + rng.integers(1500, 6000, (count, teeth))
    x0 = np.concatenate([np.zeros(count, np.int64), left.ravel()])
    y0 = np.concatenate([base.ravel(), (base + 250).repeat(teeth, axis=1).ravel()])
    x1 = np.concatenate([left[:, -1] + width[:, -1], (left + width).ravel()])
    y1 = np.concatenate([base.ravel() + 300, top.ravel()])
    return region(15 << 16, x0, y0, x1, y1)


TWO, OWN = "two_layer", "intra"
SCENES = (("vias/enclosing", *vias(1000), ("material", "empty"), 95, TWO),
          ("lines/separation", *lines(200000, 20000), ("empty", "empty"), 80, TWO),
          ("random/separation", boxes(600000, 400000, 13 << 16), boxes(600000, 400000, 14 << 16),
           ("empty", "empty"), 120, TWO),
          ("random/overlap", boxes(600000, 400000, 13 << 16), boxes(600000, 400000, 14 << 16),
           ("material", "material"), 120, TWO),
          ("random/width", boxes(1200000, 400000, 16 << 16), None, ("material", "material"), 150, OWN),
          ("combs/width", combs(2000, 500), None, ("material", "material"), 200, OWN),
          ("combs/notch", combs(2000, 500), None, ("empty", "empty"), 200, OWN))
for name, subject, other, faces, d, pool in SCENES:  # loop-ok: seven scenes
    seconds, rows = {}, {}
    for arm, budget in (("cpu", 0), ("device", 1 << 30)):  # loop-ok: two arms
        before = _kernel.lane_counters()["calls"]
        best = None
        for repeat in range(3):  # loop-ok: best of two, then one with the engine's phase lines
            if repeat == 2:
                os.environ["DAVINCI_DISTANCE_ENGINE_DEBUG"] = "1"
                print(f"distance-phases: {name} {arm}", flush=True)
            start = time.perf_counter()
            columns = subject.distance_pairs(other, faces[0], faces[1], pool, d, False, False,
                                             "euclidian", 90.0, "touching", 0, -1, True, False, True,
                                             lane_budget=budget)
            if repeat < 2:
                best = min(best or 1e9, time.perf_counter() - start)
            os.environ.pop("DAVINCI_DISTANCE_ENGINE_DEBUG", None)
        seconds[arm] = best
        rows[arm] = np.ascontiguousarray(np.asarray(columns, dtype=np.int64).T)
        calls = _kernel.lane_counters()["calls"] - before
    same = rows["cpu"].tobytes() == rows["device"].tobytes()
    edges = subject.vertex_count() + (other.vertex_count() if other is not None else 0)
    print(f"distance: {name}: edges {edges}; rows {len(rows['cpu'])}; "
          f"cpu {seconds['cpu']:.3f} s; device {seconds['device']:.3f} s; lane calls {calls}; "
          f"answers {'EXACT' if same else 'DIFFER'}", flush=True)
"""

#: The merges check's child: three scenes built to favour the device -- 2,000 rails of 500
#: abutting pins with pins standing out (each rail one coalesced cluster whose union is one
#: ring), a million random rectangles, a fill lattice of a million squares -- each merged by
#: the span merge on the CPU, then with the device's box clusters ("clusters", the default),
#: its union alone ("union") and both ("merges"), best of two each, the answers compared with
#: the CPU's.
MERGES = r"""
import os, time
import numpy as np
from davinci import _kernel
from davinci._runcontext import resolve_threads

ready, reason = _kernel.lane_configure(False, selector="", threads=resolve_threads(), deferred=False)
print("merges: nets lane", _kernel.lane_device("nets"), flush=True)
rng = np.random.default_rng(7)


def stream(x0, y0, x1, y1):
    xs = np.stack([x0, x0, x1, x1], axis=1).ravel().astype(np.int32)  # clockwise from lower left
    ys = np.stack([y0, y1, y1, y0], axis=1).ravel().astype(np.int32)
    return xs, ys, np.full(len(x0), 4, dtype=np.int64)


def rails(rows, pins):
    w = rng.integers(1, 9, (rows, pins)) * 100
    x1 = np.cumsum(w, axis=1)
    y = np.repeat(np.arange(rows)[:, None] * 2000, pins, axis=1)
    x0, x1, y = (x1 - w).ravel(), x1.ravel(), y.ravel()
    up = rng.random(x0.size) < 0.3
    return stream(np.concatenate([x0, x0[up] + 20]), np.concatenate([y, y[up] + 150]),
                  np.concatenate([x1, x0[up] + 80]), np.concatenate([y + 200, y[up] + 600]))


def scattered(n, span):
    x0, y0 = rng.integers(0, span, n), rng.integers(0, span, n)
    return stream(x0, y0, x0 + rng.integers(20, 400, n), y0 + rng.integers(20, 400, n))


def lattice(side):
    k = np.arange(side * side)
    x0, y0 = (k % side) * 300, (k // side) * 300
    return stream(x0, y0, x0 + 200, y0 + 200)


base = os.environ.get("DAVINCI_GPU_ROUTE", "")
KEY = 8 << 16
for name, scene in (("rails", rails(2000, 500)), ("random", scattered(1000000, 400000)),
                    ("lattice", lattice(1000))):  # loop-ok: three scenes
    seconds, answers, counts = {}, {}, {}
    for named in ("", "clusters", "union", "merges"):  # loop-ok: four arms
        os.environ["DAVINCI_GPU_ROUTE"] = ",".join(t for t in (base, named) if t) or "auto"
        # the box clusters are the device's by default: the CPU's arm (and the union's alone)
        # raise the device's threshold past every merge
        os.environ["DAVINCI_LANE_MERGE_MIN_BOXES"] = "65536" if named in ("clusters", "merges") else "4294967296"
        before = _kernel.lane_counters()
        best = None
        for _ in range(2):  # loop-ok: best of two
            start = time.perf_counter()
            region = _kernel.Region.from_spans(KEY, *scene)
            best = min(best or 1e9, time.perf_counter() - start)
        after = _kernel.lane_counters()
        seconds[named], answers[named] = best, region.hull_and_hole_rings()
        counts[named] = {k: after[k] - before[k] for k in after if k.startswith("merge_")}
        del region
    same = all(all(np.array_equal(a, b) for a, b in zip(answers[n], answers[""]))  # loop-ok: arms x columns
               for n in answers)
    print(f"merges: {name}: rings {len(scene[2])}; cpu {seconds['']:.3f} s; clusters {seconds['clusters']:.3f} s; "
          f"union {seconds['union']:.3f} s; merges {seconds['merges']:.3f} s; "
          f"answers {'EXACT' if same else 'DIFFER'}; device {counts['merges']}", flush=True)
os.environ["DAVINCI_GPU_ROUTE"] = base
os.environ.pop("DAVINCI_LANE_MERGE_MIN_BOXES", None)
"""

#: The routes check's child: the lane set up on every device of every route
#: (the route filter "auto", no selector), measured on the whole workloads.
ROUTES = r"""
from davinci import _kernel
from davinci._runcontext import resolve_threads
ready, reason = _kernel.lane_configure(False, selector="", threads=resolve_threads(), deferred=False)
print(_kernel.lane_choice())
"""

#: The nets check's child (connectivity, family B): the net-constrained distance checks -- a
#: props_eq and a props_ne space of 1.2 million random boxes of 2,000 nets, a props_eq and a
#: props_ne separation of two such layers -- and the net extraction of a two-layer stack of
#: 800,000 rings, each on the CPU kernels and on the lane (best of two each), the rows compared
#: as bytes and the labels as arrays.
NETS = r"""
import time
import numpy as np
from davinci import _kernel
from davinci._runcontext import resolve_threads

ready, reason = _kernel.lane_configure(False, selector="", threads=resolve_threads(), deferred=False)
print("nets: space lane", _kernel.lane_device("space"), "| nets lane", _kernel.lane_device("nets"), flush=True)
rng = np.random.default_rng(17)


def columns(n, span):
    x0, y0 = rng.integers(0, span, n), rng.integers(0, span, n)
    x1, y1 = x0 + rng.integers(20, 400, n), y0 + rng.integers(20, 400, n)
    xs = np.stack([x0, x0, x1, x1], axis=1).ravel().astype(np.int32)  # clockwise from lower left
    ys = np.stack([y0, y1, y1, y0], axis=1).ravel().astype(np.int32)
    return xs, ys, np.full(n, 4, dtype=np.int64)


a = _kernel.Region.from_spans(21 << 16, *columns(600000, 400000))
b = _kernel.Region.from_spans(22 << 16, *columns(600000, 400000))
na, nb = (rng.integers(0, 2000, r.count()).astype(np.int64) for r in (a, b))  # loop-ok: two layers
SCENES = (("random/space props_eq", None, "same", 150), ("random/space props_ne", None, "different", 150),
          ("random/separation props_eq", b, "same", 120), ("random/separation props_ne", b, "different", 120))
for name, other, match, d in SCENES:  # loop-ok: four scenes
    seconds, rows = {}, {}
    for arm, budget in (("cpu", 0), ("device", 1 << 30)):  # loop-ok: two arms
        before = _kernel.lane_counters()["net_check_calls"]
        best = None
        for _ in range(2):  # loop-ok: best of two
            start = time.perf_counter()
            got = a.distance_pairs(other, "empty", "empty", "self" if other is None else "two_layer", d, False, False,
                                   "euclidian", 90.0, "touching", 0, -1, True, False, True, net_match=match,
                                   subject_nets=na, partner_nets=nb, lane_budget=budget)
            best = min(best or 1e9, time.perf_counter() - start)
        seconds[arm], rows[arm] = best, np.ascontiguousarray(np.asarray(got, dtype=np.int64).T)
        calls = _kernel.lane_counters()["net_check_calls"] - before
    same = rows["cpu"].tobytes() == rows["device"].tobytes()
    print(f"nets: {name}: rows {len(rows['cpu'])}; cpu {seconds['cpu']:.3f} s; device {seconds['device']:.3f} s; "
          f"lane calls {calls}; answers {'EXACT' if same else 'DIFFER'}", flush=True)
stack = [columns(400000, 1200000), columns(400000, 1200000)]
links = [(0, 0), (1, 1), (0, 1)]
seconds, labels = {}, {}
for arm, minimum in (("cpu", 0), ("device", 1)):  # loop-ok: two arms
    before = _kernel.lane_counters()["net_joins"]
    best = None
    for _ in range(2):  # loop-ok: best of two
        start = time.perf_counter()
        labels[arm], stats = _kernel.net_components(stack, links, resolve_threads(), lane_min_rings=minimum,
                                                    lane_budget=1 << 30)
        best = min(best or 1e9, time.perf_counter() - start)
    seconds[arm] = best
    joins = _kernel.lane_counters()["net_joins"] - before
same = np.array_equal(labels["cpu"], labels["device"])
print(f"nets: extraction 800,000 rings, 2 layers: nets {stats['nets']}; cpu {seconds['cpu']:.3f} s; "
      f"device {seconds['device']:.3f} s; lane joins {joins}; answers {'EXACT' if same else 'DIFFER'}", flush=True)
"""

#: Exit statuses: every check passed / one failed / bad arguments / none failed but one was skipped.
EXIT_PASS, EXIT_FAIL, EXIT_USAGE, EXIT_SKIP = 0, 1, 2, 3

#: Seconds between two memory samples of a running check.
SAMPLE_S = 0.3

#: The question asked of the machine before any check: which OpenCL GPUs it
#: has, and what the package build decided about the CUDA routes (its
#: ``cuda-routes.txt``, python/_cudabuild.py). Run in a child interpreter so
#: this process never loads a driver. It prints one JSON object:
#: ``{"gpus": [...], "cuda": str, "error": str or None}``.
DETECT = r"""
import json, os, sys
sys.dont_write_bytecode = True  # testing/_gpulane.py imported from the tree: no byte code beside it
sys.path.insert(0, "testing")
try:
    import _gpulane
    import davinci
    record = os.path.join(os.path.dirname(davinci.__file__), "cuda-routes.txt")
    cuda = (open(record, encoding="utf-8").read().strip() if os.path.exists(record)
            else "no record: the package was built before the CUDA routes")
    print(json.dumps({"gpus": _gpulane.opencl_gpus(), "cuda": cuda, "error": None}))
except Exception as error:  # noqa: BLE001 -- reported as the check's failure
    print(json.dumps({"gpus": [], "cuda": "", "error": f"{type(error).__name__}: {error}"}))
"""


def detect_gpus(python):
    """Ask a child interpreter which OpenCL GPUs this machine has.

    Parameters
    ----------
    python : str
        The interpreter the engine is built for.

    Returns
    -------
    tuple
        ``(gpus, error)``: a list of ``{"name", "key"}`` dicts, and None or
        the reason the question could not be answered (the engine does not
        import, the probe raised) -- which is a failure, not a skip.
    """
    run = subprocess.run([python, "-c", DETECT], cwd=REPO, capture_output=True,
                         text=True, timeout=300, check=False)
    lines = [line for line in run.stdout.splitlines() if line.startswith("{")]
    if run.returncode != 0 or not lines:
        tail = (run.stderr or run.stdout).strip().splitlines()[-1:] or ["no output"]
        return [], f"the machine probe did not run (rc={run.returncode}): {tail[0]}"
    answer = json.loads(lines[-1])
    if answer.get("cuda"):
        print(f"[gpu-checks] CUDA routes: {answer['cuda']}", flush=True)
    return answer["gpus"], answer["error"]


def _pss_bytes(pid):
    """One process's proportional set size, or None where the kernel does not report it.

    Parameters
    ----------
    pid : str
        The process.

    Returns
    -------
    int or None
        Bytes: its private pages plus its share of every page it shares.
    """
    try:
        with open(f"/proc/{pid}/smaps_rollup", encoding="ascii") as fh:
            for line in fh:                    # loop-ok: a dozen lines
                if line.startswith("Pss:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def group_memory_bytes(pgid, mode="pss"):
    """The memory of every process in one process group.

    Parameters
    ----------
    pgid : int
        The group.
    mode : {"pss", "rss"}, optional
        ``pss`` (the default) counts a page shared by N processes as 1/N in
        each, so the sum is the group's real footprint; ``rss`` counts it
        whole in each, as ``ps -o rss`` does -- a test run's workers share
        the interpreter's and the engine's libraries, so RSS overstates the
        group several times over. A process whose PSS cannot be read counts
        its RSS.

    Returns
    -------
    int
        Bytes, summed over the group's processes. A process that exits while
        it is read is skipped.

    Notes
    -----
    O(processes on the machine): one read of ``/proc/<pid>/stat`` each, and
    of ``smaps_rollup`` or ``statm`` for the group's own.
    """
    page = os.sysconf("SC_PAGE_SIZE")
    total = 0
    for entry in os.listdir("/proc"):          # loop-ok: the machine's processes
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", encoding="ascii", errors="replace") as fh:
                fields = fh.read().rsplit(")", 1)[1].split()
            if int(fields[2]) != pgid:
                continue
            used = _pss_bytes(entry) if mode == "pss" else None
            if used is None:
                with open(f"/proc/{entry}/statm", encoding="ascii") as fh:
                    used = int(fh.read().split()[1]) * page
            total += used
        except (OSError, IndexError, ValueError):
            continue
    return total


def run_capped(command, log_path, cap_s, cap_gb, mem_mode="pss", env=None, cwd=REPO):
    """Run one command in its own process group under a time and a memory cap.

    Parameters
    ----------
    command : list of str
        The command.
    log_path : str
        Where its standard output and error go; the cap's verdict line is
        appended at the end.
    cap_s : float
        Wall-clock seconds before the whole group is killed.
    cap_gb : float
        GiB of memory, summed over the group, before it is killed.
    mem_mode : {"pss", "rss"}, optional
        How the group's memory is summed (:func:`group_memory_bytes`).
    env : dict, optional
        The environment; this process's when omitted.
    cwd : str, optional
        The command's working folder; the repository root when omitted.

    Returns
    -------
    dict
        ``rc`` (the command's exit status, or the negative signal number
        that killed it), ``elapsed_s``, ``peak_gb`` and ``cap`` (``CLEAN``,
        ``TIMEKILL`` or ``MEMKILL``).

    Notes
    -----
    THE WHOLE GROUP. A test run starts workers, and they start their own
    children (a deck runner forks); a cap on the first process alone would
    let the rest run on. The group is killed with SIGKILL, so nothing is
    left behind.
    """
    limit = cap_gb * (1 << 30)
    began = time.monotonic()
    peak, verdict = 0, "CLEAN"
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        child = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                 env=env, start_new_session=True)
        while child.poll() is None:
            used = group_memory_bytes(child.pid, mem_mode)
            peak = max(peak, used)
            if used > limit:
                verdict = f"MEMKILL {mem_mode}_gb={used / (1 << 30):.2f}"
            elif time.monotonic() - began >= cap_s:
                verdict = "TIMEKILL"
            if verdict != "CLEAN":
                os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(SAMPLE_S)
        rc = child.wait()
    elapsed = time.monotonic() - began
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"[cap] rc={rc} elapsed={elapsed:.0f}s peak_{mem_mode}_gb={peak / (1 << 30):.2f} "
                  f"caps={verdict}\n")
    return {"rc": rc, "elapsed_s": elapsed, "peak_gb": peak / (1 << 30), "cap": verdict,
            "mem_mode": mem_mode}


def pytest_counts(log_path):
    """The final pytest summary line of a log, e.g. ``40685 passed, 3 failed``.

    Parameters
    ----------
    log_path : str
        The check's log.

    Returns
    -------
    str
        The counts; when the run printed none (pytest stopped before any
        test, e.g. on a usage error), its first ``ERROR`` line; else an
        empty string.
    """
    pattern = re.compile(r"^=*\s*(\d+ (passed|failed|error|errors|skipped|deselected).*?)\s*=*$")
    found, error = "", ""
    with open(log_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:                        # loop-ok: one log
            match = pattern.match(line.strip())
            if match:
                found = match.group(1)
            elif line.startswith("ERROR") and not error:
                error = line.strip()
    return found or error


def trace_totals(path):
    """The device trace's totals for one run, as ``testing/_devicetrace.py`` wrote them.

    Parameters
    ----------
    path : str
        The trace's JSON file.

    Returns
    -------
    dict or None
        Its ``totals``; None when the run wrote no trace (it stopped before
        the end of the session).
    """
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)["totals"]
    except (OSError, ValueError, KeyError):
        return None


def pytest_command(python, paths, log_dir, name, extra):
    """The pytest command line of one check.

    Parameters
    ----------
    python : str
        The interpreter.
    paths : list of str
        Test paths, relative to the repository root.
    log_dir : str
        The log folder; the device trace's JSON is written beside the log.
    name : str
        The check.
    extra : list of str
        More pytest arguments.

    Returns
    -------
    tuple
        ``(command, trace JSON path)``.
    """
    trace = os.path.join(log_dir, f"{name}.trace.json")
    command = [python, "-m", "pytest", *paths, "-q", "--device=gpu",
               f"--rootdir={REPO}", f"--device-trace-json={trace}", *extra]
    return command, trace


def run_probe(args, log_dir):
    """The ``gpuprobe`` check: the probe test alone, capped.

    Parameters
    ----------
    args : argparse.Namespace
        The runner's options.
    log_dir : str
        The log folder.

    Returns
    -------
    dict
        ``verdict`` (PASS / FAIL), ``detail`` and the cap's numbers.
    """
    log = os.path.join(log_dir, "gpuprobe.log")
    command, trace = pytest_command(args.python, ["testing/gpu/test_device_probe.py"],
                                    log_dir, "gpuprobe", args.pytest_args)
    capped = run_capped(command, log, args.probe_cap_s, args.probe_cap_gb, args.mem_mode)
    counts = pytest_counts(log)
    ok = capped["rc"] == 0 and capped["cap"] == "CLEAN"
    detail = counts or "no pytest summary"
    totals = trace_totals(trace)
    if totals:
        detail += f"; lane calls {totals['lane_calls']}, rejected answers {totals['rejected_answers']}"
    if not ok:
        detail = f"rc={capped['rc']} {capped['cap']}; {detail} -- THE GPU IS NOT WORKING (gpuprobe.log)"
    return {"verdict": "PASS" if ok else "FAIL", "detail": detail, **capped}


def run_routes(args, log_dir):
    """The ``routes`` check: every route measured once, the report printed.

    Parameters
    ----------
    args : argparse.Namespace
        The runner's options.
    log_dir : str
        The log folder.

    Returns
    -------
    dict
        ``verdict`` (PASS when the measurement ran; the report is
        information) and ``detail``.
    """
    capped, ok = _routes_once(args, log_dir, "", {})
    # route 2 against route 3 in each named memory form, each measured in a cache of its own
    for form in [f.strip() for f in args.uvm_forms.split(",") if f.strip()]:  # loop-ok: a few forms
        print(f"[gpu-checks] route 3 form {form}:", flush=True)
        form_capped, form_ok = _routes_once(args, log_dir, f"-uvm-{form}",
                                            {"DAVINCI_GPU_ROUTE": "cuda,cuda-uvm", "DAVINCI_CUDA_UVM_FORM": form})
        capped, ok = (capped if form_ok else form_capped), ok and form_ok
    return {"verdict": "PASS" if ok else "FAIL",
            "detail": "every route measured (the lines above)" if ok else f"rc={capped['rc']} {capped['cap']}",
            **capped}


def _routes_once(args, log_dir, tag, extra):
    """One measurement of the routes: the lane's choice report, its lines printed.

    Parameters
    ----------
    args : argparse.Namespace
        The runner's options.
    log_dir : str
        The log folder.
    tag : str
        The log's and the cache's suffix.
    extra : dict
        Environment set for this measurement (the route filter, route 3's form).

    Returns
    -------
    tuple
        ``(capped, ok)``: the capped run's record, and whether it measured.
    """
    log = os.path.join(log_dir, f"routes{tag}.log")
    env = {key: value for key, value in os.environ.items()
           if key not in ("DAVINCI_GPU_ROUTE", "DAVINCI_OPENCL_DEVICE", "DAVINCI_OPENCL_ANY_DEVICE",
                          "DAVINCI_LANE_CALIBRATION_DIVISOR")}
    env["DAVINCI_OPENCL_CACHE"] = os.path.join(log_dir, f"routes-cache{tag}")
    env.update(extra)
    capped = run_capped([args.python, "-c", ROUTES], log, args.suite_cap_s, args.suite_cap_gb,
                        args.mem_mode, env=env)
    with open(log, encoding="utf-8", errors="replace") as handle:
        report = [line.strip() for line in handle if line.startswith(("space:", "nets:", "cuda-uvm:"))]
    for line in report:  # loop-ok: the two operations' lines
        print(f"[gpu-checks] {line}", flush=True)
    measured = sum(not line.startswith("cuda-uvm:") for line in report)
    return capped, capped["rc"] == 0 and capped["cap"] == "CLEAN" and measured >= 2


def run_merges(args, log_dir):
    """The ``merges`` check: the merges' device work measured against the CPU's merge.

    Parameters
    ----------
    args : argparse.Namespace
        The runner's options.
    log_dir : str
        The log folder.

    Returns
    -------
    dict
        ``verdict`` (PASS when every scene was measured and every answer
        equals the CPU's; the times are information) and ``detail``.
    """
    log = os.path.join(log_dir, "merges.log")
    capped = run_capped([args.python, "-c", MERGES], log, args.suite_cap_s, args.suite_cap_gb, args.mem_mode)
    with open(log, encoding="utf-8", errors="replace") as handle:
        report = [line.strip() for line in handle if line.startswith("merges:")]
    for line in report:  # loop-ok: a few report lines
        print(f"[gpu-checks] {line}", flush=True)
    measured = [line for line in report if "answers " in line]
    ok = (capped["rc"] == 0 and capped["cap"] == "CLEAN" and len(measured) == 3
          and all("answers EXACT" in line for line in measured))  # loop-ok: three lines
    return {"verdict": "PASS" if ok else "FAIL",
            "detail": "every scene exact (times above)" if ok else f"rc={capped['rc']} {capped['cap']}",
            **capped}


def run_distance(args, log_dir):
    """The ``distance`` check: the two-layer checks on the lane against the CPU kernels.

    Parameters
    ----------
    args : argparse.Namespace
        The runner's options.
    log_dir : str
        The log folder.

    Returns
    -------
    dict
        ``verdict`` (PASS when every scene was measured, the lane answered
        each and every answer equals the CPU's byte for byte; the times are
        information) and ``detail``.
    """
    log = os.path.join(log_dir, "distance.log")
    capped = run_capped([args.python, "-c", DISTANCE], log, args.suite_cap_s, args.suite_cap_gb, args.mem_mode)
    with open(log, encoding="utf-8", errors="replace") as handle:
        lines = [line.strip() for line in handle]
    # the engine's phase lines of each scene's last call per arm, then the measurements
    phases = ("distance-phases:", "phase=device_lane", "phase=pair_kernel", "phase=intruder_grid",
              "phase=subject_group", "phase=intruder_group", "phase=result_merge", "phase=complete")
    for line in lines:  # loop-ok: the log's lines
        if any(word in line for word in phases):  # loop-ok: a few words
            print(f"[gpu-checks] {line[:260]}", flush=True)
    report = [line for line in lines if line.startswith("distance:")]
    for line in report:  # loop-ok: a few report lines
        print(f"[gpu-checks] {line}", flush=True)
    measured = [line for line in report if "answers " in line]
    ok = (capped["rc"] == 0 and capped["cap"] == "CLEAN" and len(measured) == 7
          and all("answers EXACT" in line and "lane calls 3" in line for line in measured))  # loop-ok: seven lines
    return {"verdict": "PASS" if ok else "FAIL",
            "detail": "every scene on the lane and exact (times above)" if ok else f"rc={capped['rc']} {capped['cap']}",
            **capped}


#: A ``[CMD]`` line of the command profile (``davinci._flatlog``), as a deck run's output carries it.
CMD_LINE = re.compile(r"\[CMD\] cmd=(?P<cmd>\S+) seconds=(?P<seconds>[0-9.]+) lane_calls=(?P<lane_calls>\d+) "
                      r"lane_markers=(?P<lane_markers>\d+) net_joins=(?P<net_joins>\d+) "
                      r"relation_calls=(?P<relation_calls>\d+) merge_clusters=(?P<merge_clusters>\d+)"
                      r"(?: lane_declined=(?P<lane_declined>\d+))?(?: lane_startup=(?P<lane_startup>[0-9.]+))?"
                      r"(?: rss_mib=(?P<rss_before>-?[0-9.]+)->(?P<rss_after>-?[0-9.]+) hwm_mib=(?P<hwm_mib>-?[0-9.]+))?"
                      r" pid=(?P<pid>\d+)")


def profile_of(log_path):
    """Aggregate a deck run's ``[CMD]`` lines per command.

    Parameters
    ----------
    log_path : str
        The run's output.

    Returns
    -------
    tuple
        ``(table, total_s, drc_s)``: per command ``{"calls", "seconds", "lane_calls",
        "lane_markers", "net_joins", "relation_calls", "merge_clusters", "lane_declined",
        "lane_startup", "startups", "rss_growth_mib", "hwm_mib"}`` (``lane_startup`` and
        ``startups``: the lane's start-up seconds the command's calls paid, and how many of them
        paid one -- a fresh process each; ``rss_growth_mib``: the resident MiB the command's calls
        left behind, growth only; ``hwm_mib``: the highest resident high-water mark a call of it
        reported, 0 for a line without memory), the sum of every command's seconds, and the deck's
        own "Total DRC Run time" (0 when it printed none).
    """
    table, total, drc = {}, 0.0, 0.0
    with open(log_path, encoding="utf-8", errors="replace") as handle:
        for line in handle:  # loop-ok: the run's output
            found = CMD_LINE.search(line)
            if found is None:
                run_time = re.search(r"Total DRC Run time: ([0-9.]+) seconds", line)
                if run_time:
                    drc = float(run_time.group(1))
                continue
            empty = {"calls": 0, "seconds": 0.0, "lane_calls": 0, "lane_markers": 0, "net_joins": 0,
                     "relation_calls": 0, "merge_clusters": 0, "lane_declined": 0, "lane_startup": 0.0, "startups": 0,
                     "rss_growth_mib": 0.0, "hwm_mib": 0.0}
            row = table.setdefault(found.group("cmd"), empty)
            row["calls"] += 1
            seconds = float(found.group("seconds"))
            row["seconds"] += seconds
            total += seconds
            for key in ("lane_calls", "lane_markers", "net_joins", "relation_calls", "merge_clusters",  # loop-ok
                        "lane_declined"):
                row[key] += int(found.group(key) or 0)
            startup = float(found.group("lane_startup") or 0.0)
            row["lane_startup"] += startup
            row["startups"] += int(startup > 0)
            if found.group("hwm_mib") is not None:
                row["rss_growth_mib"] += max(float(found.group("rss_after")) - float(found.group("rss_before")), 0.0)
                row["hwm_mib"] = max(row["hwm_mib"], float(found.group("hwm_mib")))
    return table, total, drc


def run_profile(args, log_dir):
    """The ``profile`` check: a deck run on a design per gpu switch, its per-command time profile.

    Parameters
    ----------
    args : argparse.Namespace
        The runner's options: ``deck`` (the deck repository), ``design`` (the layout),
        ``design_args`` (more run_drc.py options, comma-separated), ``arms`` (the gpu switches,
        comma-separated: ``off`` runs on the host, ``auto`` lets the lane take what it takes),
        ``top`` (commands printed).
    log_dir : str
        The log folder: each arm's output is ``profile-<arm>.log`` and its run folder
        ``profile-<arm>/``.

    Returns
    -------
    dict
        ``verdict`` (PASS when every arm's run ended -- clean or with violations -- within the
        caps and carried ``[CMD]`` lines; the times are information) and ``detail``.

    Notes
    -----
    Each arm runs ``python run_drc.py --path=<design> --run_dir=<folder> <design args>`` in
    the deck's folder with ``DAVINCI_COMMAND_PROFILE=1`` and the gpu switch (``DAVINCI_GPU``;
    the device word follows it: ``cpu`` for ``off``, ``auto`` otherwise). The table prints, per
    command, the calls and seconds of every arm, the lane's counters in the last arm and its
    memory (the resident MiB its calls left behind, the highest high-water mark a call reported),
    the longest commands of the last arm first; then each arm's sum of command seconds, the
    deck's own total and the lane's totals -- so the host's share and the device's are side by side.
    """
    arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
    if not arms:
        return {"verdict": "FAIL", "detail": "no arm named"}
    runs = {arm: _profile_arm(args, log_dir, arm) for arm in arms}
    _print_profile(runs, arms, args.top)
    ok = all(run["rc"] in (0, 1) and run["cap"] == "CLEAN" and run["table"] for run in runs.values())
    return {"verdict": "PASS" if ok else "FAIL",
            "detail": (f"{len(arms)} arm(s) profiled on {os.path.basename(args.design)} (table above)" if ok
                       else "; ".join(f"{arm}: rc={runs[arm]['rc']} {runs[arm]['cap']}"
                                      f"{'' if runs[arm]['table'] else ' no [CMD] lines'}" for arm in arms)),
            "elapsed_s": sum(run["elapsed_s"] for run in runs.values()), "peak_gb": runs[arms[-1]]["peak_gb"],
            "mem_mode": runs[arms[-1]]["mem_mode"]}


def _profile_arm(args, log_dir, arm):
    """Run the deck once with one gpu switch and aggregate its command profile.

    Parameters
    ----------
    args : argparse.Namespace
        The runner's options (:func:`run_profile`).
    log_dir : str
        The log folder.
    arm : str
        The gpu switch (``off``, ``auto`` or ``on``).

    Returns
    -------
    dict
        The capped run's record (:func:`run_capped`) with ``table``, ``total`` and ``drc``
        (:func:`profile_of`).
    """
    folder = os.path.join(log_dir, f"profile-{arm}")
    log = os.path.join(log_dir, f"profile-{arm}.log")
    extra = [token for token in args.design_args.split(",") if token]
    env = dict(os.environ)
    env.update(DAVINCI_COMMAND_PROFILE="1", DAVINCI_GPU=arm, DAVINCI_DEVICE="cpu" if arm == "off" else "auto")
    capped = run_capped([args.python, "run_drc.py", f"--path={args.design}", f"--run_dir={folder}", *extra],
                        log, args.suite_cap_s, args.suite_cap_gb, args.mem_mode, env=env, cwd=args.deck)
    table, total, drc = profile_of(log)
    print(f"[gpu-checks] profile {arm}: rc {capped['rc']} {capped['cap']} wall {capped['elapsed_s']:.1f} s "
          f"peak {capped['peak_gb']:.2f} GiB {capped['mem_mode']}; deck total {drc:.1f} s; "
          f"{sum(r['calls'] for r in table.values())} routed commands, {total:.1f} s in them", flush=True)
    return {"table": table, "total": total, "drc": drc, **capped}


def _print_profile(runs, arms, top):
    """Print the per-command table (the last arm's longest first) and each arm's totals.

    Parameters
    ----------
    runs : dict
        Per arm, :func:`_profile_arm`'s record.
    arms : list of str
        The arms, in their run order.
    top : int
        How many commands to print.
    """
    last = runs[arms[-1]]["table"]
    names = sorted(last, key=lambda n: -last[n]["seconds"])[:top]
    head = "".join(f"{arm + ' calls':>11s}{arm + ' s':>10s}" for arm in arms)
    print(f"[gpu-checks] {'command':24s}{head}{'lane calls':>11s}{'declined':>9s}{'markers':>10s}{'joins':>7s}"
          f"{'relations':>10s}{'rss+ MiB':>10s}{'hwm MiB':>10s}", flush=True)
    for name in names:  # loop-ok: the top commands
        cells = "".join(f"{runs[arm]['table'].get(name, {}).get('calls', 0):>11d}"
                        f"{runs[arm]['table'].get(name, {}).get('seconds', 0.0):>10.2f}" for arm in arms)
        row = last[name]
        print(f"[gpu-checks] {name[:24]:24s}{cells}{row['lane_calls']:>11d}{row['lane_declined']:>9d}"
              f"{row['lane_markers']:>10d}{row['net_joins']:>7d}{row['relation_calls']:>10d}"
              f"{row['rss_growth_mib']:>10.0f}{row['hwm_mib']:>10.0f}", flush=True)
    for arm in arms:  # loop-ok: the arms named
        table = runs[arm]["table"]
        print(f"[gpu-checks] profile {arm}: commands {sum(r['seconds'] for r in table.values()):.1f} s of the deck's "
              f"{runs[arm]['drc']:.1f} s; lane calls {sum(r['lane_calls'] for r in table.values())}, "
              f"declined {sum(r['lane_declined'] for r in table.values())}, "
              f"start-ups {sum(r['startups'] for r in table.values())} "
              f"({sum(r['lane_startup'] for r in table.values()):.1f} s), "
              f"net joins {sum(r['net_joins'] for r in table.values())}, "
              f"relation calls {sum(r['relation_calls'] for r in table.values())}, "
              f"merge clusters {sum(r['merge_clusters'] for r in table.values())}", flush=True)


def run_nets(args, log_dir):
    """The ``nets`` check: the connectivity family's device work against the CPU kernels.

    Parameters
    ----------
    args : argparse.Namespace
        The runner's options.
    log_dir : str
        The log folder.

    Returns
    -------
    dict
        ``verdict`` (PASS when every scene was measured, the lane answered
        each and every answer equals the CPU's; the times are information)
        and ``detail``.
    """
    log = os.path.join(log_dir, "nets.log")
    capped = run_capped([args.python, "-c", NETS], log, args.suite_cap_s, args.suite_cap_gb, args.mem_mode)
    with open(log, encoding="utf-8", errors="replace") as handle:
        report = [line.strip() for line in handle if line.startswith("nets:")]
    for line in report:  # loop-ok: a few report lines
        print(f"[gpu-checks] {line}", flush=True)
    measured = [line for line in report if "answers " in line]
    took = all("lane calls 2" in line or "lane joins" in line and "lane joins 0" not in line  # loop-ok: five lines
               for line in measured)
    ok = (capped["rc"] == 0 and capped["cap"] == "CLEAN" and len(measured) == 5 and took
          and all("answers EXACT" in line for line in measured))  # loop-ok: five lines
    return {"verdict": "PASS" if ok else "FAIL",
            "detail": "every scene on the lane and exact (times above)" if ok else f"rc={capped['rc']} {capped['cap']}",
            **capped}


def run_suite(args, log_dir):
    """The ``unitsgpu-full`` check: the whole suite on the GPU, capped.

    Parameters
    ----------
    args : argparse.Namespace
        The runner's options.
    log_dir : str
        The log folder.

    Returns
    -------
    dict
        ``verdict`` (PASS / FAIL), ``detail`` and the cap's numbers.
    """
    log = os.path.join(log_dir, "unitsgpu-full.log")
    command, trace = pytest_command(
        args.python, ["testing/unit", "testing/tools", "testing/gpu"], log_dir,
        "unitsgpu-full", ["-n", args.workers, *args.pytest_args])
    capped = run_capped(command, log, args.suite_cap_s, args.suite_cap_gb, args.mem_mode)
    totals = trace_totals(trace)
    ok = capped["rc"] == 0 and capped["cap"] == "CLEAN"
    detail = pytest_counts(log) or "no pytest summary"
    # the failed tests' ids, so the summary says which (at most 40)
    with open(log, encoding="utf-8", errors="replace") as handle:
        failed = [line.rstrip() for line in handle if line.startswith(("FAILED ", "ERROR "))]
    for line in failed[:40]:  # loop-ok: a bounded list of failure lines
        print(f"[gpu-checks] {line[:300]}", flush=True)
    if totals:
        detail += (f"; lane calls {totals['lane_calls']} (net joins {totals['net_joins']}), "
                   f"declined {totals['declined']}, rejected answers {totals['rejected_answers']}, "
                   f"read-back failures {totals['read_back_failures']}")
        ok = ok and totals["rejected_answers"] == 0
    else:
        detail += "; the device trace wrote no totals"
        ok = False
    if not ok:
        detail = f"rc={capped['rc']} {capped['cap']}; {detail}"
    return {"verdict": "PASS" if ok else "FAIL", "detail": detail, **capped}


def parse_arguments(argv):
    """The runner's command line.

    Parameters
    ----------
    argv : list of str
        The arguments after the program name.

    Returns
    -------
    argparse.Namespace
        The options; ``checks`` is the tuple of checks to run.
    """
    parser = argparse.ArgumentParser(
        prog="python -m testing.gpu_checks",
        description="Run the two GPU checks (gpuprobe, then unitsgpu-full) on this machine's OpenCL GPU.")
    parser.add_argument("check", nargs="?", default="all", choices=(*CHECKS, *EXTRA_CHECKS, "all"),
                        help="which check to run (default: all, the probe first; routes only when named)")
    parser.add_argument("--log-dir", default=None,
                        help="where the logs go (default: a new folder under the system temp)")
    parser.add_argument("--python", default=sys.executable,
                        help="the interpreter the engine is built for (default: this one)")
    parser.add_argument("--opencl-device", default=None, metavar="SELECTOR",
                        help="the GPU to test, as DAVINCI_OPENCL_DEVICE takes it: a PCI address, "
                             "<platform>:<device> indices or part of its name (default: that "
                             "variable, else the first GPU the machine probe lists)")
    parser.add_argument("--route", default=None, metavar="ROUTES",
                        help="the compute routes the checks reach the GPU by, as DAVINCI_GPU_ROUTE "
                             "takes it: opencl, cuda (CUDA without unified memory), cuda-uvm (CUDA with "
                             "unified memory), a comma-separated list, or a device-work name such as "
                             "relations or clusters that names work for the lane beside every route "
                             "(default: that variable, else opencl)")
    parser.add_argument("--uvm-forms", default="", metavar="FORMS",
                        help="routes: also measure route 2 against route 3 in each of these memory forms "
                             "alone (DAVINCI_CUDA_UVM_FORM: managed, staged, advised, mapped, system; "
                             "comma-separated), each in a fresh cache (the plain measurement offers the four "
                             "placed forms at once)")
    parser.add_argument("--workers", default="auto",
                        help="pytest-xdist workers for unitsgpu-full (default: auto)")
    parser.add_argument("--probe-cap-s", type=float, default=180.0)
    parser.add_argument("--probe-cap-gb", type=float, default=4.0)
    parser.add_argument("--suite-cap-s", type=float, default=3600.0)
    parser.add_argument("--suite-cap-gb", type=float, default=14.0)
    parser.add_argument("--mem-mode", choices=("pss", "rss"), default="pss",
                        help="how a check's process group's memory is summed against its cap: "
                             "pss counts shared pages once across the workers (default), rss "
                             "counts them in every process")
    parser.add_argument("--deck", default=None, metavar="DIR",
                        help="profile: the rule-deck repository to run (its run_drc.py)")
    parser.add_argument("--design", default=None, metavar="PATH",
                        help="profile: the layout the deck runs on")
    parser.add_argument("--design-args", default="", metavar="ARGS",
                        help="profile: more run_drc.py options, comma-separated (e.g. --mp=4,--max_threads=8)")
    parser.add_argument("--arms", default="off,auto", metavar="ARMS",
                        help="profile: the gpu switches to run, comma-separated (default: off,auto)")
    parser.add_argument("--top", type=int, default=25,
                        help="profile: how many commands to print, the longest first (default: 25)")
    parser.add_argument("pytest_args", nargs="*", default=[],
                        help="after --: more pytest arguments for both checks")
    args = parser.parse_args(argv)
    args.checks = CHECKS if args.check == "all" else (args.check,)
    if args.check == "profile" and not (args.deck and args.design):
        parser.error("profile needs --deck DIR and --design PATH")
    return args


def main(argv=None):
    """Run the asked checks and print one verdict line per check.

    Parameters
    ----------
    argv : list of str, optional
        The arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        The exit status (:data:`EXIT_PASS`, :data:`EXIT_FAIL`,
        :data:`EXIT_SKIP`).
    """
    args = parse_arguments(sys.argv[1:] if argv is None else argv)
    if args.opencl_device is not None:
        # every check's process inherits it; the lane reads nothing else
        os.environ["DAVINCI_OPENCL_DEVICE"] = args.opencl_device
    if args.route is not None:
        # likewise the route (testing/_gpulane.py names opencl when it is unset)
        os.environ["DAVINCI_GPU_ROUTE"] = args.route
    log_dir = args.log_dir or os.path.join(
        tempfile.gettempdir(), f"davinci-gpu-checks-{os.getuid()}", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(log_dir, exist_ok=True)
    print(f"[gpu-checks] logs -> {log_dir}", flush=True)
    results = {}
    gpus, error = detect_gpus(args.python)
    if error:
        results = {name: {"verdict": "FAIL", "detail": f"the machine probe failed: {error}"}
                   for name in args.checks}
    elif not gpus:
        reason = "this machine has no OpenCL GPU (the machine probe found none)"
        results = {name: {"verdict": "SKIP", "detail": reason} for name in args.checks}
    else:
        print("[gpu-checks] OpenCL GPU(s): " + ", ".join(f"{g['name']} ({g['key']})" for g in gpus),
              flush=True)
        working = True
        if "gpuprobe" in args.checks:
            print("[gpu-checks] gpuprobe ...", flush=True)
            results["gpuprobe"] = run_probe(args, log_dir)
            working = results["gpuprobe"]["verdict"] == "PASS"
        if "unitsgpu-full" in args.checks:
            if working:
                print("[gpu-checks] unitsgpu-full ...", flush=True)
                results["unitsgpu-full"] = run_suite(args, log_dir)
            else:
                results["unitsgpu-full"] = {
                    "verdict": "SKIP",
                    "detail": "THE GPU IS NOT WORKING -- the probe failed; no device test ran"}
        if "routes" in args.checks:
            print("[gpu-checks] routes ...", flush=True)
            results["routes"] = run_routes(args, log_dir)
        if "merges" in args.checks:
            print("[gpu-checks] merges ...", flush=True)
            results["merges"] = run_merges(args, log_dir)
        if "distance" in args.checks:
            print("[gpu-checks] distance ...", flush=True)
            results["distance"] = run_distance(args, log_dir)
        if "profile" in args.checks:
            print("[gpu-checks] profile ...", flush=True)
            results["profile"] = run_profile(args, log_dir)
        if "nets" in args.checks:
            print("[gpu-checks] nets ...", flush=True)
            results["nets"] = run_nets(args, log_dir)
    print("==== GPU checks ====")
    for name in args.checks:                   # loop-ok: two checks
        result = results[name]
        timing = (f" [{result['elapsed_s']:.0f} s, peak {result['peak_gb']:.2f} GiB "
                  f"{result['mem_mode']}]"
                  if "elapsed_s" in result else "")
        print(f"  {result['verdict']:4s}  {name:13s} {result['detail']}{timing}")
    verdicts = [results[name]["verdict"] for name in args.checks]
    if "FAIL" in verdicts:
        status = EXIT_FAIL
    elif "SKIP" in verdicts:
        status = EXIT_SKIP
    else:
        status = EXIT_PASS
    print(f"==== {verdicts.count('FAIL')} failed, {verdicts.count('SKIP')} skipped, "
          f"{verdicts.count('PASS')} passed (exit {status}) ====")
    return status


def _drop_own_byte_code():
    """Remove the byte code ``python -m testing.gpu_checks`` cached for this file in the tree.

    Notes
    -----
    A run leaves the checkout as it found it (testing/README.md). Run as a
    module, this file is compiled and cached beside it (``testing/__pycache__``)
    before a line of it runs, unless the interpreter was started with a prefix
    or without byte code; the test runs it starts redirect their own. Only this
    file's own cache entry goes, and its folder when nothing else is in it. O(1).
    """
    import importlib.util

    if sys.pycache_prefix or sys.flags.dont_write_bytecode:
        return
    cached = importlib.util.cache_from_source(os.path.abspath(__file__))
    for path, remove in ((cached, os.remove), (os.path.dirname(cached), os.rmdir)):
        try:
            remove(path)
        except OSError:
            pass  # absent, or the folder holds something else: left as it is


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["deckmem"]:
            # a deck's memory per table, arm against arm: a diagnostic beside the GPU
            # checks, reached through this entry (testing/deck_memory.py)
            from testing.deck_memory import main as deck_memory
            sys.exit(deck_memory(sys.argv[2:]))
        sys.exit(main())
    finally:
        _drop_own_byte_code()
