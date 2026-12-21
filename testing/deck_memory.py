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
"""A rule deck's memory, one engine against another: the ``deckmem`` diagnostic.

The servers' test helper runs pytest and ``python -m testing.gpu_checks``,
nothing else, so this diagnostic is reached through that module's entry::

    python -m testing.gpu_checks deckmem --design=<layout> \\
        --arm=<name>:<python>:<deck folder> --arm=<name>:<python>:<deck folder> \\
        [--design-args=--mp=4,--max_threads=24,--max_memory_gb=21] [--rounds=2] \\
        [--trace] [--top=25] [--log-dir=<folder>]

WHAT RUNS. An arm is an interpreter (an environment with an engine installed)
and a rule deck's folder: the deck's ``run_drc.py`` runs on the design in that
folder, in a process group of its own, its ``--run_dir`` under the log folder.
The rounds alternate the arms' order (A B, then B A, ...), so a drift of the
machine favours neither arm.

WHAT IT MEASURES, per run:

* the wall time, and the process group's peak memory: the proportional set
  size of every process in the group (a page the workers share counted once),
  sampled three times a second; beside it, the rise of this process's cgroup
  (``memory.current``, sampled with it, over its value at the run's start):
  the gate's measure, which also counts page cache and helper processes that
  leave the process group;
* the parallel runner's own lines (the decks' ``parallel_tables.py``), from
  the run's output and its log files: per forked table ``[PAR] table=..
  peak_private_mib=.. base_mib=..`` (base: the parent that forked them) and
  the run's "run total at most .. MiB as read";
* the md5 of the reports: the arms must answer the same;
* with ``--trace``, per engine call the deck makes (an OUTERMOST call into the
  engine's Python package from outside it): the process's resident size at
  the call's start, its peak inside the call and at its end (see `SITE`).
  ``run_drc.py`` starts the deck as a child interpreter, so the trace is a
  ``sitecustomize`` module put on that run's ``PYTHONPATH``: every interpreter
  of the run loads it. Each process writes its rows to a file of its own; a
  process is named by the first rule it writes.

WHAT IT PRINTS (the helper shows only the last lines of the output, so it is
short): one line per run; the tables whose median peak private memory differs
most between the first two arms, the largest growth first, and the sums; with
``--trace``, per process the engine call its peak fell in, and the engine calls
whose rise above their start differs most.

The exit status is 0 when every run ended as a deck run does (0 clean, 1 with
violations), 1 otherwise, 2 for bad arguments.

NOT A TEST and not part of CI: a diagnostic run by hand on a machine that has
the layouts and the decks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time

from testing.gpu_checks import SAMPLE_S, _pss_bytes, group_memory_bytes

#: The parallel runner's line per forked table, and its run total.
PAR = re.compile(r"\[PAR\] table=(\S+) wall=([\d.]+) cpu=[\d.]+ threads=(\d+) "
                 r"peak_private_mib=(\d+) base_mib=(\d+)")
TOTAL = re.compile(r"run total at most (\d+) MiB as read")
#: The same line's admission events: tables paused, stopped, out of their share, re-run alone.
EVENTS = re.compile(r"paused (\d+), stopped (\d+), out of their share (\d+), re-run alone (\d+)")

GIB = float(1 << 30)

#: The ``--trace`` module, written as ``sitecustomize.py`` into a folder of the
#: run's own that goes first on its ``PYTHONPATH`` (so every interpreter of the
#: run, the deck child that ``run_drc.py`` starts included, loads it at start-up).
#: Where ``DECKMEM_TRACE`` names a folder, a profile hook (on every thread: the
#: decks' runner forks its table workers from a thread of its own) measures every
#: OUTERMOST call into the engine's package from outside it: the process's peak
#: resident size is reset to its current one when the call starts
#: (``/proc/self/clear_refs`` "5", Linux >= 4.0) and read back (``VmHWM``) when
#: it returns, so the peak is the call's own. Its private bytes (``smaps_rollup``
#: Private_Clean + Private_Dirty) are read when it returns: their growth since the
#: previous call's return counts pages it copied from the parent on write, which
#: the resident size cannot show. A call whose peak, end or private bytes lie a
#: MiB or more from where it started writes one JSON row: name, resident at the
#: start, peak, resident at the end (KiB), seconds, private bytes, their growth
#: (KiB). Rows go to
#: ``<DECKMEM_TRACE>/<pid>.jsonl``, line-buffered (the deck's workers end with
#: ``os._exit``). The engine is located, not imported: the deck imports it when
#: it would anyway.
SITE = r'''
"""deckmem's trace (testing/deck_memory.py), on this run's PYTHONPATH only."""
import importlib.util, json, os, sys, time

_SPEC = importlib.util.find_spec("davinci") if os.environ.get("DECKMEM_TRACE") else None
PKG = (_SPEC.submodule_search_locations[0] + os.sep) if _SPEC is not None else None
OUT = os.environ.get("DECKMEM_TRACE")
FLOOR_KIB = 1024
# the engine's command wrappers (cmdscope, _flatlog, _cppcmds, ...): named by the command they wrap
WRAPPERS = ("call", "command", "wrapper", "inner", "wrapped")
state = {"pid": None, "fh": None, "top": None, "named": False}


def note(row):
    if state["pid"] != os.getpid():
        state.update(pid=os.getpid(), named=False,
                     fh=open(os.path.join(OUT, f"{os.getpid()}.jsonl"), "a", buffering=1))
    state["fh"].write(json.dumps(row) + "\n")


def status():
    peak = 0
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                peak = int(line.split()[1])
            elif line.startswith("VmRSS:"):
                return peak, int(line.split()[1])
    return peak, 0


def private():
    total = 0
    with open("/proc/self/smaps_rollup") as fh:
        for line in fh:
            if line.startswith(("Private_Clean:", "Private_Dirty:")):
                total += int(line.split()[1])
    return total


def measure(frame, event):
    if event == "call" and state["top"] is None:
        code, caller = frame.f_code, frame.f_back
        if code.co_filename.startswith(PKG) and (
                caller is None or not caller.f_code.co_filename.startswith(PKG)):
            if code.co_name == "output" and code.co_argcount > 1 and (
                    state["pid"] != os.getpid() or not state["named"]):
                note(["@output", str(frame.f_locals.get(code.co_varnames[1]))])
                state["named"] = True
            if state.get("private_pid") != os.getpid():
                state.update(private_pid=os.getpid(), private=private())
            label = code.co_name
            if label in WRAPPERS:              # a command wrapper: the command it wraps
                scope = frame.f_locals
                named = scope.get("name")
                label = named if isinstance(named, str) else getattr(scope.get("method"), "__name__", label)
            with open("/proc/self/clear_refs", "w") as fh:
                fh.write("5")
            state["top"] = (frame, label, status()[1], time.perf_counter())
    elif event == "return" and state["top"] is not None and frame is state["top"][0]:
        _, name, start, began = state["top"]
        state["top"] = None
        peak, end = status()
        held = private()
        grew, state["private"] = held - state["private"], held
        if peak - start >= FLOOR_KIB or abs(end - start) >= FLOOR_KIB or abs(grew) >= FLOOR_KIB:
            note([name, start, peak, end, round(time.perf_counter() - began, 3), held, grew])


def hook(frame, event, arg):
    try:
        measure(frame, event)
    except Exception as error:  # the deck's run must not change: the trace stops instead
        state["top"] = None
        sys.setprofile(None)
        sys.stderr.write(f"deckmem trace: stopped in {os.getpid()}: {error!r}\n")


if PKG is not None:
    # every thread: the decks' parallel runner forks its table workers from a thread of its
    # own ("table-forker"), so a worker runs on that thread, not on the main one
    import threading
    threading.setprofile(hook)
    sys.setprofile(hook)
'''


def parse_arguments(argv):
    """The diagnostic's command line.

    Parameters
    ----------
    argv : list of str
        The arguments after ``deckmem``.

    Returns
    -------
    argparse.Namespace
        The switches, with ``arms`` a list of ``(name, python, deck folder)``
        and ``design_args`` a list of ``run_drc.py`` switches.
    """
    parser = argparse.ArgumentParser(
        prog="python -m testing.gpu_checks deckmem",
        description="A rule deck's memory per table (and per engine call), arm against arm.")
    parser.add_argument("--design", required=True, help="the layout every arm checks")
    parser.add_argument("--arm", action="append", required=True, metavar="NAME:PYTHON:DECK",
                        help="an interpreter with an engine, and a deck folder (repeat; the "
                             "first two are compared)")
    parser.add_argument("--design-args", default="",
                        help="run_drc.py switches, comma-separated (e.g. --mp=4,--max_threads=24)")
    parser.add_argument("--rounds", type=int, default=1, help="runs per arm (medians are compared)")
    parser.add_argument("--trace", action="store_true",
                        help="also note the high-water rise of every outermost engine call")
    parser.add_argument("--top", type=int, default=25, help="rows of each comparison printed")
    parser.add_argument("--cap-s", type=float, default=1800.0, help="seconds before a run is killed")
    parser.add_argument("--log-dir", default=None)
    args = parser.parse_args(argv)
    args.arms = []
    for spec in args.arm:                      # loop-ok: a few arms
        parts = spec.split(":", 2)
        if len(parts) != 3 or not all(parts):
            parser.error(f"--arm takes NAME:PYTHON:DECK, not {spec!r}")
        args.arms.append(tuple(parts))
    args.design_args = [switch for switch in args.design_args.split(",") if switch]
    return args


def reports_md5(run_dir):
    """One md5 over every report a run wrote, in path order.

    Parameters
    ----------
    run_dir : str
        The run's folder.

    Returns
    -------
    str
        The hex digest (of no bytes when the run wrote no report).
    """
    digest = hashlib.md5()
    paths = []
    for root, _, files in os.walk(run_dir):    # loop-ok: one run's folder
        paths.extend(os.path.join(root, name) for name in files if name.endswith(".lyrdb"))
    for path in sorted(paths):                 # loop-ok: a run's reports
        digest.update(os.path.relpath(path, run_dir).encode())
        with open(path, "rb") as fh:
            digest.update(fh.read())
    return digest.hexdigest()


#: What an arm's interpreter is: its Python, NumPy and engine versions and the
#: C library's, so a difference between arms that is the environment's shows.
VERSIONS = (
    "import platform, sys, numpy, davinci; "
    "print('python', sys.version.split()[0], 'numpy', numpy.__version__, "
    "'davinci', getattr(davinci, '__version__', '?'), 'libc', '-'.join(platform.libc_ver()))")


def arm_versions(python):
    """One line naming an arm interpreter's Python, NumPy, engine and C library versions.

    Parameters
    ----------
    python : str
        The arm's interpreter.

    Returns
    -------
    str
        The line, or what went wrong.
    """
    try:
        done = subprocess.run([python, "-c", VERSIONS], capture_output=True, text=True, timeout=120,
                              check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return f"cannot ask: {error}"
    if done.returncode != 0:
        return f"exit {done.returncode}: {done.stderr.strip()[-200:]}"
    return done.stdout.strip()[:200] or "no answer"


def cgroup_current():
    """The memory this process's cgroup holds now (cgroup v2 ``memory.current``).

    Returns
    -------
    int or None
        Bytes: every process of the group's scope, page cache included --
        what a gate's ``memory.peak`` counts, helper processes in their own
        process groups too. None where the file cannot be read.
    """
    try:
        with open("/proc/self/cgroup", encoding="ascii") as fh:
            path = next(line.split(":", 2)[2].strip() for line in fh if line.startswith("0::"))
        with open(f"/sys/fs/cgroup{path}/memory.current", encoding="ascii") as fh:
            return int(fh.read())
    except (OSError, StopIteration, ValueError, IndexError):
        return None


#: The parts of the cgroup's memory.stat a sample keeps (bytes).
STAT_KEYS = ("anon", "file", "shmem", "kernel")


def cgroup_parts(group):
    """Where this process's cgroup holds its memory, and what runs in it outside a process group.

    Parameters
    ----------
    group : int
        The process group of the run (its first process's pid).

    Returns
    -------
    tuple or None
        ``(parts, outside, names)``: ``memory.stat``'s :data:`STAT_KEYS` in
        bytes; the summed PSS of the cgroup's processes in neither ``group``
        nor this process (a helper that set a process group of its own); and
        their command names. None where the cgroup cannot be read.
    """
    try:
        with open("/proc/self/cgroup", encoding="ascii") as fh:
            path = next(line.split(":", 2)[2].strip() for line in fh if line.startswith("0::"))
        with open(f"/sys/fs/cgroup{path}/memory.stat", encoding="ascii") as fh:
            parts = {k: int(v) for k, v in (line.split() for line in fh) if k in STAT_KEYS}
        with open(f"/sys/fs/cgroup{path}/cgroup.procs", encoding="ascii") as fh:
            pids = [int(p) for p in fh.read().split()]
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    outside, names = 0, set()
    for pid in pids:                           # loop-ok: the cgroup's processes
        try:
            with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as fh:
                head, tail = fh.read().rsplit(")", 1)
            if pid == os.getpid() or int(tail.split()[2]) == group:
                continue
            outside += _pss_bytes(str(pid)) or 0
            names.add(head.split("(", 1)[1][:15])
        except (OSError, IndexError, ValueError):
            continue
    return parts, outside, names


def read_trace(folder):
    """What a traced run's processes noted, per process.

    Parameters
    ----------
    folder : str
        The run's trace folder (one ``<pid>.jsonl`` per process).

    Returns
    -------
    dict
        ``{process name: {"rises": {call: KiB}, "peak": (KiB, call, start
        KiB), "grown": {call: KiB}, "private": KiB}}``: per engine call name
        the largest rise of a call of it above its start, the process's highest
        peak with the call it fell in and that call's start, per call name the
        private bytes its calls added in all, and the most private bytes the
        process held. A process is named by the first rule it wrote, else
        ``silent#<k>``, the k-th largest peak of those that wrote none (the
        runner, the deck's parent: so two arms' compare); two processes of one
        name (a table re-run) keep the larger.
    """
    processes = {}
    for name in sorted(os.listdir(folder)):    # loop-ok: one file per process
        label, rises, peak, grown, held = f"pid{name.split('.')[0]}", {}, (0, "", 0), {}, 0
        with open(os.path.join(folder, name), encoding="utf-8") as fh:
            for line in fh:                    # loop-ok: the process's rows
                row = json.loads(line)
                if row[0] == "@output":
                    label = row[1] if label.startswith("pid") else label
                    continue
                call, start, top = row[0], row[1], row[2]
                rises[call] = max(rises.get(call, 0), top - start)
                peak = max(peak, (top, call, start))
                grown[call] = grown.get(call, 0) + row[6]
                held = max(held, row[5])
        known = processes.get(label)
        if known is None or known["peak"] < peak:
            processes[label] = {"rises": rises, "peak": peak, "grown": grown, "private": held}
    # processes that wrote no rule (the runner, the deck's parent) are named by their
    # peak's rank instead of their pid, so the two arms' are compared with each other
    silent = sorted((p for p in processes if p.startswith("pid")), key=lambda p: processes[p]["peak"], reverse=True)
    for rank, label in enumerate(silent, 1):   # loop-ok: a few processes
        processes[f"silent#{rank}"] = processes.pop(label)
    return processes


def run_once(arm, args, label, log_dir):
    """Run the deck once for one arm and read what it measured.

    Parameters
    ----------
    arm : tuple of str
        ``(name, python, deck folder)``.
    args : argparse.Namespace
        The switches.
    label : str
        The run's name (its folder under ``log_dir``).
    log_dir : str
        Where the runs' folders go.

    Returns
    -------
    dict
        ``arm``, ``label``, ``rc``, ``wall`` (s), ``peak`` (bytes, the group's
        sampled PSS), ``cgroup`` (bytes the cgroup rose by, sampled; None
        where it cannot be read), ``tables`` (``{table: (peak private MiB, wall s,
        threads)}``), ``base`` and ``total`` (MiB, or None), ``events`` (the
        runner's tables paused/stopped/out of their share/re-run alone, or
        "-"), ``md5``, ``tail`` (the output's last lines) and ``trace``
        (:func:`read_trace`, or None). The reports are removed once hashed;
        the logs stay.
    """
    name, python, deck = arm
    folder = os.path.join(log_dir, label)
    run_dir = os.path.join(folder, "rd")
    os.makedirs(run_dir, exist_ok=True)
    command = [python, "run_drc.py", f"--path={args.design}", f"--run_dir={run_dir}",
               *args.design_args]
    env = dict(os.environ)
    trace = os.path.join(folder, "trace") if args.trace else None
    if trace:
        site = os.path.join(folder, "site")
        os.makedirs(trace, exist_ok=True)
        os.makedirs(site, exist_ok=True)
        with open(os.path.join(site, "sitecustomize.py"), "w", encoding="utf-8") as fh:
            fh.write(SITE)
        env["DECKMEM_TRACE"] = trace
        env["PYTHONPATH"] = os.pathsep.join(p for p in (site, env.get("PYTHONPATH")) if p)
    log_path = os.path.join(folder, "stdout.log")
    start_cg, start_parts = cgroup_current(), (cgroup_parts(0) or ({}, 0, set()))[0]
    began, peak, peak_cg, at_peak, outside = time.monotonic(), 0, 0, {}, (0, set())
    with open(log_path, "w", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=deck, stdout=log, stderr=subprocess.STDOUT, env=env,
                                 start_new_session=True)
        while child.poll() is None:
            peak = max(peak, group_memory_bytes(child.pid, "pss"))
            now, parts = cgroup_current() or 0, cgroup_parts(child.pid)
            if parts is not None:
                if now > peak_cg:
                    at_peak = {k: v - start_parts.get(k, 0) for k, v in parts[0].items()}
                if parts[1] > outside[0]:
                    outside = (parts[1], parts[2])
            peak_cg = max(peak_cg, now)
            if time.monotonic() - began >= args.cap_s:
                os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(SAMPLE_S)
        rc = child.wait()
    wall = time.monotonic() - began
    with open(log_path, encoding="utf-8", errors="replace") as fh:
        output = fh.read()
    text, reports = output, []
    for root, _, files in os.walk(run_dir):    # loop-ok: one run's folder
        reports.extend(os.path.join(root, f) for f in files if f.endswith(".lyrdb"))
        for log_name in sorted(f for f in files if f.endswith(".log")):  # loop-ok: its logs
            with open(os.path.join(root, log_name), encoding="utf-8", errors="replace") as fh:
                text += "\n" + fh.read()
    found = list(PAR.finditer(text))
    total, events = TOTAL.search(text), EVENTS.search(text)
    result = {"arm": name, "label": label, "rc": rc, "wall": wall, "peak": peak,
              "cgroup": peak_cg - start_cg if start_cg is not None and peak_cg else None,
              "parts": at_peak, "outside": outside,
              "tables": {m.group(1): (int(m.group(4)), float(m.group(2)), int(m.group(3)))
                         for m in found},
              "base": int(found[0].group(5)) if found else None,
              "total": int(total.group(1)) if total else None,
              "events": "/".join(events.groups()) if events else "-",
              "md5": reports_md5(run_dir), "tail": output.splitlines()[-8:],
              "trace": read_trace(trace) if trace else None}
    for path in reports:                       # loop-ok: the run's reports
        os.remove(path)                        # compared by md5, not kept; the logs stay
    return result


def _median(values):
    """The median of the values, or None when there are none."""
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def table_rows(runs, first, second):
    """Per table, the two arms' median peak private MiB and walls.

    Parameters
    ----------
    runs : list of dict
        :func:`run_once` results.
    first, second : str
        The arms compared.

    Returns
    -------
    list of tuple
        ``(growth MiB, table, first MiB, second MiB, first wall, second wall)``,
        the largest growth first; a table one arm did not run counts 0 there.
    """
    names = sorted(set().union(*(run["tables"] for run in runs)))
    rows = []
    for table in names:                        # loop-ok: the deck's tables
        cells = []
        for arm in (first, second):            # loop-ok: two arms
            seen = [run["tables"][table] for run in runs if run["arm"] == arm and table in run["tables"]]
            cells.append((_median([s[0] for s in seen]) or 0, _median([s[1] for s in seen]) or 0.0))
        rows.append((cells[1][0] - cells[0][0], table, cells[0][0], cells[1][0], cells[0][1],
                     cells[1][1]))
    return sorted(rows, key=lambda row: (-row[0], row[1]))


def print_trace(runs, first, second, top):
    """Print, per process, where its peak fell, and the engine calls whose rises differ most.

    Parameters
    ----------
    runs : list of dict
        :func:`run_once` results; the first traced run of each arm is read.
    first, second : str
        The arms compared.
    top : int
        Rows printed per part.
    """
    traced = {}
    for run in runs:                           # loop-ok: a few runs
        if run["trace"] is not None:
            traced.setdefault(run["arm"], run["trace"])
    if first not in traced or second not in traced:
        print("  trace: no traced run of both arms")
        return
    a_arm, b_arm = traced[first], traced[second]
    none = {"rises": {}, "peak": (0, "-", 0), "grown": {}, "private": 0}
    procs = sorted(set(a_arm) | set(b_arm),
                   key=lambda p: -(b_arm.get(p, none)["private"] - a_arm.get(p, none)["private"]))
    print(f"  per process (named by its first rule), most private MiB and peak resident MiB, "
          f"{first} -> {second}; the engine call the peak fell in (its start MiB):")
    for proc in procs[:max(3, top // 4)]:      # loop-ok: the printed rows
        a, b = a_arm.get(proc, none), b_arm.get(proc, none)
        (pa, ca, sa), (pb, cb, sb) = a["peak"], b["peak"]
        print(f"    {proc[:16]:16s} priv {a['private'] / 1024:5.0f} {b['private'] / 1024:5.0f} "
              f"{(b['private'] - a['private']) / 1024:+5.0f}  peak {pa / 1024:5.0f} {pb / 1024:5.0f}  "
              f"{ca[:20]} ({sa / 1024:.0f}) / {cb[:20]} ({sb / 1024:.0f})")
    for key, what in (("rises", "largest rise of one call above its start (transient)"),
                      ("grown", "private bytes its calls added (kept, or copied from the parent)")):
        rows = []
        for proc in procs:                     # loop-ok: processes x calls
            got_a, got_b = a_arm.get(proc, none)[key], b_arm.get(proc, none)[key]
            rows.extend((got_b.get(call, 0) - got_a.get(call, 0), proc, call, got_a.get(call, 0),
                         got_b.get(call, 0)) for call in set(got_a) | set(got_b))
        rows.sort(key=lambda row: (-abs(row[0]), row[1], row[2]))
        print(f"  per engine call, {what}, MiB, {first} -> {second} (largest difference first):")
        for delta, proc, call, a, b in rows[:max(3, top // 2)]:  # loop-ok: the printed rows
            print(f"    {proc[:16]:16s} {call[:28]:28s} {a / 1024:7.0f} {b / 1024:7.0f} {delta / 1024:+7.0f}")


def print_summary(args, runs):
    """Print the runs and the comparison of the first two arms.

    Parameters
    ----------
    args : argparse.Namespace
        The switches.
    runs : list of dict
        :func:`run_once` results, in run order.
    """
    print("==== deckmem ====")
    for run in runs:                           # loop-ok: a few runs
        rise = f"{run['cgroup'] / GIB:5.2f}" if run["cgroup"] is not None else "  -  "
        print(f"  {run['label']:12s} rc {run['rc']} wall {run['wall']:6.1f} s  peak {run['peak'] / GIB:5.2f} "
              f"GiB pss, cgroup +{rise} GiB  run total {run['total']} MiB  base {run['base']} MiB  "
              f"{len(run['tables'])} tables  p/s/o/r {run['events']}  reports {run['md5'][:12]}")
        if run.get("parts"):
            parts = " ".join(f"{k} {v / GIB:+.2f}" for k, v in sorted(run["parts"].items()))
            print(f"      cgroup's rise at its peak, GiB: {parts}; most outside the run's process group: "
                  f"{run['outside'][0] / GIB:.2f} GiB ({', '.join(sorted(run['outside'][1]))[:60] or '-'})")
        if run["rc"] not in (0, 1):
            print("\n".join("      | " + line[:150] for line in run["tail"]))
    if len(args.arms) < 2:
        return
    first, second = args.arms[0][0], args.arms[1][0]
    rows = table_rows(runs, first, second)
    if rows:
        print(f"  per table, median peak private MiB, {first} -> {second} (largest growth first; "
              f"{len(rows)} tables; walls in s):")
        for growth, table, a, b, wa, wb in rows[:args.top]:  # loop-ok: the printed rows
            print(f"    {table[:24]:24s} {a:7.0f} {b:7.0f} {growth:+7.0f}   wall {wa:7.1f} {wb:7.1f}")
        print(f"  sum of the tables' peaks: {sum(r[2] for r in rows):.0f} -> {sum(r[3] for r in rows):.0f} "
              f"MiB ({sum(r[0] for r in rows):+.0f})")
    for key, unit, scale in (("base", "MiB", 1.0), ("total", "MiB", 1.0), ("peak", "GiB", GIB),
                             ("cgroup", "GiB", GIB), ("wall", "s", 1.0)):  # loop-ok: five measures
        a = _median([run[key] for run in runs if run["arm"] == first])
        b = _median([run[key] for run in runs if run["arm"] == second])
        if a is not None and b is not None:
            print(f"  median {key}: {a / scale:.2f} -> {b / scale:.2f} {unit} ({(b - a) / scale:+.2f})")
    if args.trace:
        print_trace(runs, first, second, args.top)


def main(argv=None):
    """Run every arm, round by round, and print what they measured.

    Parameters
    ----------
    argv : list of str, optional
        The arguments after ``deckmem``; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0 when every run ended as a deck run does (0 or 1), else 1.
    """
    args = parse_arguments(sys.argv[1:] if argv is None else argv)
    log_dir = args.log_dir or tempfile.mkdtemp(prefix="davinci-deckmem-")
    log_dir = os.path.join(log_dir, "deckmem")
    os.makedirs(log_dir, exist_ok=True)
    print(f"[deckmem] {len(args.arms)} arm(s) x {args.rounds} round(s) on {args.design}; "
          f"logs -> {log_dir}", flush=True)
    for name, python, _ in args.arms:          # loop-ok: a few arms
        print(f"[deckmem] {name}: {arm_versions(python)}", flush=True)
    runs = []
    for index in range(args.rounds):           # loop-ok: a few rounds
        order = args.arms if index % 2 == 0 else args.arms[::-1]
        for arm in order:                      # loop-ok: a few arms
            run = run_once(arm, args, f"{arm[0]}_r{index + 1}", log_dir)
            print(f"[deckmem] {run['label']}: rc {run['rc']}, {run['wall']:.1f} s, group peak "
                  f"{run['peak'] / GIB:.2f} GiB, cgroup rise "
                  f"{(run['cgroup'] or 0) / GIB:.2f} GiB", flush=True)
            runs.append(run)
    print_summary(args, runs)
    return 0 if all(run["rc"] in (0, 1) for run in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
