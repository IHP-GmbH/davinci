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

#: Exit statuses: every check passed / one failed / bad arguments / none failed but one was skipped.
EXIT_PASS, EXIT_FAIL, EXIT_USAGE, EXIT_SKIP = 0, 1, 2, 3

#: Seconds between two memory samples of a running check.
SAMPLE_S = 0.3

#: The question asked of the machine before any check: which OpenCL GPUs it
#: has. Run in a child interpreter so this process never loads a driver. It
#: prints one JSON object: ``{"gpus": [...], "error": str or None}``.
DETECT = r"""
import json, sys
sys.path.insert(0, "testing")
try:
    import _gpulane
    print(json.dumps({"gpus": _gpulane.opencl_gpus(), "error": None}))
except Exception as error:  # noqa: BLE001 -- reported as the check's failure
    print(json.dumps({"gpus": [], "error": f"{type(error).__name__}: {error}"}))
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


def run_capped(command, log_path, cap_s, cap_gb, mem_mode="pss", env=None):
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
        child = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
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
    parser.add_argument("check", nargs="?", default="all", choices=(*CHECKS, "all"),
                        help="which check to run (default: all, the probe first)")
    parser.add_argument("--log-dir", default=None,
                        help="where the logs go (default: a new folder under the system temp)")
    parser.add_argument("--python", default=sys.executable,
                        help="the interpreter the engine is built for (default: this one)")
    parser.add_argument("--opencl-device", default=None, metavar="SELECTOR",
                        help="the GPU to test, as DAVINCI_OPENCL_DEVICE takes it: a PCI address, "
                             "<platform>:<device> indices or part of its name (default: that "
                             "variable, else the first GPU the machine probe lists)")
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
    parser.add_argument("pytest_args", nargs="*", default=[],
                        help="after --: more pytest arguments for both checks")
    args = parser.parse_args(argv)
    args.checks = CHECKS if args.check == "all" else (args.check,)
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


if __name__ == "__main__":
    sys.exit(main())
