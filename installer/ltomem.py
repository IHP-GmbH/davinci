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
"""The tuned build's LTO memory, MEASURED on this machine (install.sh --tune).

How many link-time optimisation jobs a link may run depends on how much
memory each job takes, and that depends on the compiler, its version and
the engine being built -- so it is measured here, not assumed:

* ``watch``: while install.sh builds the engine, every GCC LTO process under
  the installer (``lto1-wpa``: the whole-program step, ``lto1-ltrans``: one
  job) is sampled; at the end its peak memory is written to the machine's
  record, ``<cache>/davinci/machine/lto-memory.json``;
* ``jobs``: before a build, the record gives the jobs per link for the memory
  available NOW: ``(available - the whole-program steps' measured peak) /
  one job's measured peak``, at most every usable CPU. With no record for this
  compiler yet (the first tuned build on the machine) it is every usable CPU,
  and that build is measured;
* ``show``: the record, one line.

No size is assumed anywhere: every figure is this machine's own measurement.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time


def _kind(pid):
    """Whether a process is GCC's whole-program LTO step, an LTO job, or neither.

    Parameters
    ----------
    pid : int

    Returns
    -------
    str or None
        ``"wpa"`` (the whole-program step), ``"ltrans"`` (one job) or None.
        The compiler is ``lto1`` (GCC names its processes ``lto1-wpa`` /
        ``lto1-ltrans``); which step it runs is read from its own command line
        (``-fwpa`` / ``-fltrans``). ``lto1-wpa-stream`` helpers are forks of the
        whole-program step that share its memory: not counted twice.
    """
    try:
        with open(f"/proc/{pid}/comm", encoding="utf-8") as handle:
            comm = handle.read().strip()
    except OSError:
        return None
    if not comm.startswith("lto1") or comm.endswith("-stream"):
        return None
    if "ltrans" in comm:
        return "ltrans"
    if "wpa" in comm:
        return "wpa"
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as handle:
            argv = handle.read().split(b"\0")
    except OSError:
        return None
    if b"-fltrans" in argv:
        return "ltrans"
    if b"-fwpa" in argv:
        return "wpa"
    return None


def record_path():
    """This machine's record of the measured LTO memory.

    Returns
    -------
    str
        ``$XDG_CACHE_HOME/davinci/machine/lto-memory.json`` (``~/.cache``
        when unset): beside the engine's own machine profile.
    """
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "davinci", "machine", "lto-memory.json")


def compiler_id(compiler):
    """The compiler's identity: the first line of ``--version``.

    Parameters
    ----------
    compiler : str

    Returns
    -------
    str
        Empty when it cannot be run.
    """
    try:
        done = subprocess.run([compiler, "--version"], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True, check=False, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ""
    return (done.stdout.splitlines() or [""])[0].strip()


def usable_cpus():
    """The CPUs this process may use (its affinity: taskset and containers count).

    Returns
    -------
    int
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def available_bytes(root="/"):
    """The memory a build may use now: MemAvailable, or less under a cgroup limit.

    Parameters
    ----------
    root : str, optional
        The filesystem root (a test points it at a fake one).

    Returns
    -------
    int or None
    """
    found = []
    try:
        with open(os.path.join(root, "proc/meminfo"), encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    found.append(int(line.split()[1]) * 1024)
                    break
    except (OSError, ValueError, IndexError):
        pass
    try:
        with open(os.path.join(root, "proc/self/cgroup"), encoding="utf-8") as handle:
            path = next((line.strip()[3:] for line in handle if line.startswith("0::")), None)
        if path is not None:
            group = os.path.join(root, "sys/fs/cgroup", path.lstrip("/"))
            with open(os.path.join(group, "memory.max"), encoding="utf-8") as handle:
                limit = handle.read().strip()
            if limit != "max":
                with open(os.path.join(group, "memory.current"), encoding="utf-8") as handle:
                    found.append(max(0, int(limit) - int(handle.read().strip())))
    except (OSError, ValueError, StopIteration):
        pass
    return min(found) if found else None


def read_record(path, compiler):
    """The measurement for this compiler, or None.

    Parameters
    ----------
    path : str
    compiler : str
        :func:`compiler_id` of the compiler that will build.

    Returns
    -------
    dict or None
        None when there is no record, it is unreadable, it was measured with
        another compiler, or it holds no job measurement.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("compiler") != compiler:
        return None
    if not record.get("ltrans_job_peak_bytes"):
        return None
    return record


def plan_jobs(record, cpus, available):
    """The LTO jobs per link, and why.

    Parameters
    ----------
    record : dict or None
        :func:`read_record`.
    cpus : int
        :func:`usable_cpus`.
    available : int or None
        :func:`available_bytes`.

    Returns
    -------
    tuple of (int, str)
    """
    if record is None:
        return cpus, (f"{cpus} (every usable CPU): no measurement for this compiler on this "
                      "machine yet -- this build is measured")
    if available is None:
        return cpus, f"{cpus} (every usable CPU): the available memory cannot be read"
    whole = int(record.get("wpa_concurrent_peak_bytes") or 0)
    job = int(record["ltrans_job_peak_bytes"])
    fits = (available - whole) // job
    jobs = max(1, min(cpus, fits))
    gib = 2 ** 30
    return jobs, (f"{jobs}: {available / gib:.1f} GiB available now, measured {whole / gib:.2f} GiB "
                  f"for the whole-program steps + {job / gib:.2f} GiB a job "
                  f"({record.get('measured', '?')}), {cpus} usable CPUs")


def _children(pid):
    """Every descendant of ``pid`` (from /proc's parent links)."""
    parents = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="utf-8") as handle:
                stat = handle.read()
            parents[int(name)] = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
    found, frontier = set(), {pid}
    while frontier:
        frontier = {child for child, parent in parents.items() if parent in frontier} - found
        found |= frontier
    return found


def _status_kib(pid, field):
    """One ``/proc/<pid>/status`` field in KiB (0 when gone)."""
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def sample(root_pid, seen):
    """One sample of the LTO processes under ``root_pid``.

    Parameters
    ----------
    root_pid : int
    seen : dict
        pid -> [kind, peak KiB]; updated with each process's own peak (VmHWM).

    Returns
    -------
    tuple of (int, int)
        The whole-program steps' resident KiB at this moment (summed), and how
        many LTO jobs were running.
    """
    whole = jobs = 0
    for pid in _children(root_pid):
        kind = _kind(pid)
        if kind is None:
            continue
        peak = _status_kib(pid, "VmHWM")
        entry = seen.setdefault(pid, [kind, 0])
        entry[1] = max(entry[1], peak)
        if kind == "wpa":
            whole += _status_kib(pid, "VmRSS")
        else:
            jobs += 1
    return whole, jobs


def watch(path, root_pid, compiler, jobs_used, period):
    """Sample until SIGTERM / SIGINT, then write the record (when anything was seen).

    Parameters
    ----------
    path : str
    root_pid : int
        The installer's process: every LTO process of the build is under it.
    compiler : str
        :func:`compiler_id`.
    jobs_used : int
        The jobs per link this build was given.
    period : float
        Seconds between samples.
    """
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    seen, whole_peak, jobs_peak = {}, 0, 0
    available = available_bytes()
    while not stop:
        whole, jobs = sample(root_pid, seen)
        whole_peak, jobs_peak = max(whole_peak, whole), max(jobs_peak, jobs)
        time.sleep(period)
    wpa = [peak for kind, peak in seen.values() if kind == "wpa"]
    ltrans = [peak for kind, peak in seen.values() if kind == "ltrans"]
    if not ltrans:
        print("lto-memory: no LTO job was seen; the record is left as it was")
        return
    record = {"compiler": compiler, "measured": time.strftime("%Y-%m-%d %H:%M"),
              "cpus": usable_cpus(), "available_bytes_at_start": available,
              "jobs_per_link_used": jobs_used,
              "wpa_processes": len(wpa), "wpa_peak_bytes": max(wpa, default=0) * 1024,
              "wpa_concurrent_peak_bytes": max(whole_peak, max(wpa, default=0)) * 1024,
              "ltrans_processes": len(ltrans), "ltrans_job_peak_bytes": max(ltrans) * 1024,
              "ltrans_at_once_peak": jobs_peak}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1)
    os.replace(temp, path)
    print("lto-memory: " + show_line(record))


def show_line(record):
    """The record in one line.

    Parameters
    ----------
    record : dict or None

    Returns
    -------
    str
    """
    if not record:
        return "no measurement on this machine yet"
    gib = 2 ** 30
    return (f"measured {record.get('measured', '?')}: whole-program step "
            f"{record.get('wpa_peak_bytes', 0) / gib:.2f} GiB (at once "
            f"{record.get('wpa_concurrent_peak_bytes', 0) / gib:.2f}), one LTO job "
            f"{record.get('ltrans_job_peak_bytes', 0) / gib:.2f} GiB, "
            f"{record.get('ltrans_processes', 0)} jobs, up to {record.get('ltrans_at_once_peak', 0)} "
            f"at once with {record.get('jobs_per_link_used', '?')} per link")


def main(argv=None):
    """The command line (install.sh calls it)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("jobs", "watch", "show"))
    parser.add_argument("--record", default=None)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--root", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--period", type=float, default=0.2)
    args = parser.parse_args(argv)
    path = args.record or record_path()
    ident = compiler_id(args.compiler)
    if args.action == "jobs":
        jobs, why = plan_jobs(read_record(path, ident), usable_cpus(), available_bytes())
        print(jobs)
        print(why, file=sys.stderr)
    elif args.action == "watch":
        watch(path, args.root or os.getppid(), ident, args.jobs, args.period)
    else:
        try:
            with open(path, encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            record = None
        print(show_line(record))
    return 0


if __name__ == "__main__":
    sys.exit(main())
