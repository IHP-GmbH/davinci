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
"""The install plan: what to put into the davinci environment, and why.

``python3 installer/plan.py report`` prints the hardware report and the
plan this machine would get, and installs nothing -- it runs anywhere a
Python 3.6+ exists. ``install.sh`` calls ``plan`` (the same, plus the
questions and a file of shell variables) and ``preload`` (after the
install: make the environment's own run-time libraries visible to the
engine).

Every optional run-time is the user's choice (``--runtimes``):
``local`` installs it INSIDE the environment from conda-forge (always
possible, no root), ``system`` through the package manager (root, or the
command is printed for the administrator), ``skip`` leaves it out. The
engine opens each such library only if it is present, so any choice gives
a working install; a skipped run-time only means that device is not used.
"""

import argparse
import glob
import json
import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hwdetect  # noqa: E402  (beside this file, not an installed module)
from hwdetect import (CHOICE_MEANING, GLIBC_FLOOR, RUNTIMES,  # noqa: E402
                      version_tuple)

DEFAULT_CONDA_PYTHON = "3.12"
DRIVER_GPUS = ("nvidia", "amdgpu", "i915", "xe")
#: Libraries the hardware probe looks for that no measured-faster compute in
#: this release uses: detected, but not printed in the report.
UNREPORTED_LIBRARIES = ("clblast", "intel_gpu_l0", "intel_npu_umd",
                        "level_zero", "openvino", "vulkan", "xrt")


def _gpus(facts, vendor=None, with_driver=True):
    """The GPUs, optionally of one vendor and only those with a driver.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    vendor : str or None
        A PCI vendor id (``"10de"``, ``"1002"``, ``"8086"``).
    with_driver : bool
        Keep only GPUs bound to a compute-capable kernel driver.

    Returns
    -------
    list of dict
        The matching device entries.
    """
    return [d for d in facts["devices"] if d["kind"] == "gpu"
            and (vendor is None or d["vendor"] == vendor)
            and (not with_driver or d["driver"] in DRIVER_GPUS)]


def _intel_gpu_ready(facts):
    """Whether an Intel GPU already has its OpenCL and Level Zero driver.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    bool
        True when both are installed.
    """
    icd = any("intel" in name.lower() for name in facts["icds"]["opencl"])
    return icd and bool(facts["libraries"]["intel_gpu_l0"]["path"])


def needed_runtimes(facts):
    """Which optional run-times this hardware can use, and why.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    dict
        ``RUNTIMES`` key -> the reason; a run-time this hardware cannot
        use is absent.
    """
    reasons = {}
    gpus = _gpus(facts)
    if gpus:
        # A GPU with its driver: a CPU-only OpenCL driver (PoCL) alone is
        # no reason, the C++ route is faster on the CPU than OpenCL there.
        names = ", ".join(g["name"] for g in gpus)
        reasons["opencl"] = "for " + names
    # Only the OpenCL loader used by the GPU lane is offered. Other
    # libraries and device run-times are probed but not offered.
    return reasons


def _present(key, facts):
    """Where a run-time already is (``"system"`` / ``"environment"``).

    Parameters
    ----------
    key : str
        A ``RUNTIMES`` key.
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    str or None
        Where it was found, or None.
    """
    if key == "intel_gpu":
        return "system" if _intel_gpu_ready(facts) else None
    library = {"opencl": "opencl", "level_zero": "level_zero",
               "vulkan": "vulkan"}[key]
    return facts["libraries"][library]["where"]


def _default_choice(key, mode, manager, env):
    """The choice when the user gave none.

    Parameters
    ----------
    key : str
        A ``RUNTIMES`` key.
    mode : str
        ``root`` or ``user``.
    manager : str or None
        The package manager.
    env : str
        ``conda`` or ``venv``.

    Returns
    -------
    str
        ``local``, ``system`` or ``skip``.
    """
    spec = RUNTIMES[key]
    if mode == "root" and manager and spec.get(manager):
        return "system"
    if spec["conda"] if env == "conda" else spec["pip"]:
        return "local"
    return "skip"


def runtime_plan(facts, options, env):
    """One entry per run-time the hardware can use: choice and packages.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        ``mode``, ``runtimes`` (key or ``"*"`` -> choice).
    env : str
        ``conda`` or ``venv``.

    Returns
    -------
    list of dict
        ``key``, ``title``, ``why``, ``choice``, ``present``,
        ``packages`` (for the choice), ``note``.
    """
    manager = facts["build"]["package_manager"]
    out = []
    for key, why in needed_runtimes(facts).items():
        spec, present = RUNTIMES[key], _present(key, facts)
        asked = options["runtimes"].get(key, options["runtimes"].get("*"))
        choice = asked or ("present" if present else
                           _default_choice(key, options["mode"], manager, env))
        entry = {"key": key, "title": spec["title"], "why": why,
                 "purpose": spec["purpose"], "present": present,
                 "choice": choice, "packages": [], "note": ""}
        _fill_packages(entry, spec, manager, env)
        out.append(entry)
    return out


def _fill_packages(entry, spec, manager, env):
    """Set an entry's packages for its choice, or a note why there are none.

    Parameters
    ----------
    entry : dict
        A ``runtime_plan`` entry, changed in place.
    spec : dict
        Its ``RUNTIMES`` record.
    manager : str or None
        The package manager.
    env : str
        ``conda`` or ``venv``.
    """
    if entry["choice"] == "local":
        entry["packages"] = spec["conda"] if env == "conda" else spec["pip"]
        if not entry["packages"]:
            entry["note"] = ("not on PyPI: a local install needs the conda "
                             "environment (--env=conda)")
    elif entry["choice"] == "system":
        entry["packages"] = spec.get(manager or "", [])
        if not entry["packages"]:
            entry["note"] = ("no %s package for it: choose local, or install "
                             "it by hand" % (manager or "distribution"))


def driver_findings(facts):
    """Driver-level problems: reported, never installed by this script.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    list of str
        One sentence each.
    """
    out = []
    for gpu in _gpus(facts, with_driver=False):
        if gpu["driver"] not in DRIVER_GPUS:
            out.append("%s has no compute driver (bound: %s): install the "
                       "vendor's driver (root) to use it" % (
                           gpu["name"], gpu["driver"] or "none"))
    if _gpus(facts, "10de") and not any(
            "nvidia" in n for n in facts["icds"]["opencl"]):
        out.append("NVIDIA OpenCL ICD missing: it ships with the driver "
                   "packages (Ubuntu: libnvidia-compute-<version>)")
    if _gpus(facts, "1002") and not facts["icds"]["opencl"]:
        out.append("AMD GPU without an OpenCL driver: ROCm's "
                   "rocm-opencl-runtime or Mesa's rusticl (root)")
    return out


def choose_environment(facts, options):
    """The single environment: conda (micromamba) or a venv, and its Python.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        ``env`` (``auto`` / ``conda`` / ``venv``), ``python``.

    Returns
    -------
    dict
        ``kind``, ``python_version``, ``python_path`` (venv only),
        ``problem`` (None or why it cannot be made).
    """
    kind = "venv" if options["env"] == "venv" else "conda"
    if kind == "conda":
        version = options["python"] or _wheel_python(options) \
            or DEFAULT_CONDA_PYTHON
        return {"kind": kind, "python_version": version, "python_path": "",
                "problem": None if facts["build"]["fetch"] else
                "neither curl nor wget is installed to fetch micromamba"}
    usable = [p for p in facts["pythons"] if p["venv"]
              and (not options["python"] or p["version"] == options["python"])]
    if usable:
        return {"kind": kind, "python_version": usable[0]["version"],
                "python_path": usable[0]["path"], "problem": None}
    packages = _python_packages(facts) if options["mode"] == "root" else []
    if packages:
        return {"kind": kind, "python_version": "", "python_path": "",
                "packages": packages, "problem": None}
    return {"kind": kind, "python_version": "", "python_path": "",
            "problem": "no Python 3.10-3.14 with venv; use --env=conda"}


def _python_packages(facts):
    """The system packages that give a Python 3.10+ with venv (root mode).

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    list of str
        Packages for the machine's package manager; empty when unknown.
    """
    manager = facts["build"]["package_manager"]
    if manager in ("dnf", "yum"):
        # Enterprise Linux 8 / 9 ship 3.6 / 3.9 as python3; 3.11 is packaged.
        return ["python3"] if facts["os"]["id"] == "fedora" else ["python3.11"]
    return {"apt": ["python3", "python3-venv"], "zypper": ["python311"],
            "pacman": ["python"]}.get(manager, [])


def _wheels(options):
    """The engine wheels in the wheelhouse, by CPython version.

    Parameters
    ----------
    options : dict
        ``wheelhouse`` (a folder or "").

    Returns
    -------
    dict
        ``"3.12"`` -> the wheel's path.
    """
    found = {}
    folder = options.get("wheelhouse") or ""
    for path in glob.glob(os.path.join(folder, "davinci-*-cp3*-manylinux*.whl")):
        tag = os.path.basename(path).split("-")[2]
        found["3." + tag[3:]] = path
    return found


def _wheel_python(options):
    """The Python a conda environment should get to match a wheel.

    Parameters
    ----------
    options : dict
        ``wheelhouse``.

    Returns
    -------
    str or None
        ``3.12`` if there is a cp312 wheel, else the newest one present.
    """
    wheels = _wheels(options)
    if DEFAULT_CONDA_PYTHON in wheels:
        return DEFAULT_CONDA_PYTHON
    return max(wheels, key=version_tuple) if wheels else None


def choose_engine(facts, options, env):
    """The engine: a prebuilt wheel when one fits, else a source build.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        ``wheelhouse``, ``source`` (the engine checkout or "").
    env : dict
        ``choose_environment`` output.

    Returns
    -------
    dict
        ``kind`` (``wheel`` / ``source``), ``path``, ``why``, ``build``
        (packages a source build needs, for the environment or the system),
        ``problem``.
    """
    if env.get("packages"):
        # root mode installs the Python first; install.sh plans the engine
        # again once that Python exists.
        return {"kind": "pending", "path": "", "build": [], "problem": None,
                "why": "chosen once the system Python is installed"}
    glibc = version_tuple(facts["os"]["glibc"])
    wheel = _wheels(options).get(env["python_version"])
    fits = facts["os"]["machine"] == "x86_64" and glibc >= GLIBC_FLOOR
    if wheel and fits:
        return {"kind": "wheel", "path": wheel, "build": [], "problem": None,
                "why": "prebuilt manylinux_2_28 wheel (glibc %s)"
                % facts["os"]["glibc"]}
    why = ("no wheel for Python %s" % env["python_version"]) if fits else \
        "this machine (%s, glibc %s) takes no manylinux_2_28 wheel" % (
            facts["os"]["machine"], facts["os"]["glibc"])
    source = options.get("source") or ""
    if not source or not os.path.isfile(os.path.join(source, "python",
                                                     "setup.py")):
        return {"kind": "source", "path": source, "build": [], "why": why,
                "problem": why + ", and no engine source to build"}
    return {"kind": "source", "path": source, "why": why + ": source build",
            "build": _build_packages(facts, options, env), "problem": None}


def _build_packages(facts, options, env):
    """Packages a source build needs that the machine lacks.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        ``mode``.
    env : dict
        ``choose_environment`` output.

    Returns
    -------
    list of str
        conda packages (conda environment) or system packages (venv).
    """
    if env["kind"] == "conda":
        return ["cxx-compiler", "zlib"]
    build = facts["build"]
    if build["cxx"] and version_tuple(build["cxx_version"]) >= (11,) \
            and build["zlib_header"]:
        return []
    return {"apt": ["g++", "zlib1g-dev", "python3-dev"],
            "dnf": ["gcc-c++", "zlib-devel", "python3-devel"],
            "yum": ["gcc-c++", "zlib-devel", "python3-devel"],
            "zypper": ["gcc-c++", "zlib-devel", "python3-devel"],
            "pacman": ["gcc", "zlib"]}.get(build["package_manager"], [])


def build_jobs(facts):
    """Parallel compilers for a source build: ~1 GiB each, never above CPUs.

    The memory is the machine's available memory, or the control group's
    headroom when that is smaller (a container or CI runner with a memory
    limit); the CPUs are those this process may use (its affinity).

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    int
        At least 1.
    """
    memory = facts["memory"]["available_gib"] or facts["memory"]["total_gib"]
    limit = facts["memory"].get("limit_gib")
    if limit is not None:
        memory = min(memory, limit) if memory else limit
    cpus = facts["cpu"].get("usable_threads") or facts["cpu"]["threads"]
    return max(1, min(cpus, int(memory) - 1))


def decide(facts, options):
    """The whole plan.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        ``mode``, ``prefix``, ``env``, ``python``, ``runtimes``,
        ``wheelhouse``, ``source``.

    Returns
    -------
    dict
        ``options``, ``environment``, ``engine``, ``runtimes``,
        ``drivers``, ``system_packages``, ``conda_packages``,
        ``pip_packages``, ``build_jobs``, ``problems``.
    """
    env = choose_environment(facts, options)
    engine = choose_engine(facts, options, env)
    runtimes = runtime_plan(facts, options, env["kind"])
    plan = {"options": options, "environment": env, "engine": engine,
            "runtimes": runtimes,
            "drivers": driver_findings(facts), "build_jobs": build_jobs(facts),
            "problems": [p for p in (env["problem"], engine["problem"]) if p]}
    _collect_packages(plan, env["kind"])
    if facts["os"]["machine"] != "x86_64":
        plan["problems"].append("only Linux x86-64 is supported")
    return plan


def _collect_packages(plan, env_kind):
    """Gather the package lists ``install.sh`` installs, by installer.

    Parameters
    ----------
    plan : dict
        The plan, changed in place.
    env_kind : str
        ``conda`` or ``venv``.
    """
    system, conda, pip = [], [], []
    for entry in plan["runtimes"]:
        target = {"system": system, "local": conda if env_kind == "conda"
                  else pip}.get(entry["choice"])
        if target is not None:
            target += [p for p in entry["packages"] if p not in target]
    if env_kind == "conda":
        conda += [p for p in plan["engine"]["build"] if p not in conda]
        if any(e["key"] == "opencl" and e["choice"] == "local"
               for e in plan["runtimes"]):
            conda.append("ocl-icd-system")
    else:
        system += [p for p in plan["environment"].get("packages", []) +
                   plan["engine"]["build"] if p not in system]
    plan.update(system_packages=system, conda_packages=conda,
                pip_packages=pip)


def ask_runtimes(plan, facts, ask=input, say=print):
    """Ask, per run-time the user did not fix by flag, local / system / skip.

    Parameters
    ----------
    plan : dict
        The plan; its ``options["runtimes"]`` gains the answers.
    facts : dict
        ``hwdetect.detect`` output (the plan is decided again from it).
    ask, say : callable
        Input and output (the tests pass their own).

    Returns
    -------
    dict
        The plan decided again with the answers.
    """
    answers = dict(plan["options"]["runtimes"])
    for entry in plan["runtimes"]:
        if entry["key"] in answers or "*" in answers or entry["present"]:
            continue
        say("\n%s -- %s (%s)" % (entry["title"], entry["purpose"],
                                 entry["why"]))
        for choice in ("local", "system", "skip"):
            say("  %-7s %s" % (choice, CHOICE_MEANING[choice]))
        reply = ask("  choice [%s]: " % entry["choice"]).strip().lower()
        answers[entry["key"]] = reply if reply in CHOICE_MEANING \
            else entry["choice"]
    options = dict(plan["options"], runtimes=answers)
    return decide(facts, options)


def _device_lines(facts):
    """The hardware part of the report.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    list of str
        Report lines.
    """
    osf, cpu, mem = facts["os"], facts["cpu"], facts["memory"]
    lines = ["machine   %s, %s, kernel %s, glibc %s%s" % (
        osf["pretty"], osf["machine"], osf["kernel"], osf["glibc"],
        ", in a %s container" % osf["container"] if osf["container"] else ""),
        "cpu       %s, %d threads, %s (%s)" % (
            cpu["model"], cpu["threads"], cpu["level"],
            " ".join(cpu["flags"]) or "-"),
        "memory    %.1f GiB, %.1f GiB available%s" % (
            mem["total_gib"], mem["available_gib"],
            "" if mem.get("limit_gib") is None
            else ", %.1f GiB left under this control group's limit" % mem["limit_gib"])]
    gpus = [dev for dev in facts["devices"] if dev["kind"] == "gpu"]
    for dev in gpus:
        lines.append("%-9s %s [%s:%s]%s, driver %s" % (
            dev["kind"], dev["name"], dev["vendor"], dev["device"],
            " (integrated)" if dev["integrated"] else "",
            dev["driver"] or "NONE"))
    if not gpus:
        lines.append("gpu       none found on the PCI bus")
    if facts["nvidia"]["driver"]:
        lines.append("nvidia    driver %s; %s" % (facts["nvidia"]["driver"], (
            "; ".join("%s %s cc %s" % (g["name"], g["memory"],
                                       g["compute_cap"])
                      for g in facts["nvidia"]["gpus"]) or "nvidia-smi absent")))
    return lines


def _library_lines(facts):
    """The run-time library part of the report.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    list of str
        Report lines.
    """
    lines = []
    for key, hit in sorted(facts["libraries"].items()):
        if key not in UNREPORTED_LIBRARIES:
            lines.append("  %-14s %s" % (key, hit["path"] or "-"))
    icds = facts["icds"]
    lines.append("  OpenCL ICDs    %s" % (", ".join(icds["opencl"]) or "-"))
    rocm = facts["rocm"]
    lines.append("  ROCm           %s%s" % (rocm["version"] or "-",
                                            ", /dev/kfd" if rocm["kfd"] else ""))
    return lines


def _plan_lines(plan):
    """The decision part of the report.

    Parameters
    ----------
    plan : dict
        ``decide`` output.

    Returns
    -------
    list of str
        Report lines.
    """
    opt, env, eng = plan["options"], plan["environment"], plan["engine"]
    lines = ["mode      %s, environment %s (%s, Python %s)" % (
        opt["mode"], opt["prefix"], env["kind"], env["python_version"] or "?"),
        "engine    %s: %s" % (eng["kind"], eng["why"])]
    if eng["kind"] == "source":
        lines.append("build     %d parallel compilers" % plan["build_jobs"])
    for entry in plan["runtimes"]:
        state = entry["choice"] if not entry["present"] or \
            entry["choice"] != "present" else "present (%s)" % entry["present"]
        lines.append("runtime   %-11s %-8s %s%s" % (
            entry["key"], state, " ".join(entry["packages"]),
            " -- " + entry["note"] if entry["note"] else ""))
    if not plan["runtimes"]:
        lines.append("runtime   none: no GPU the engine can open here")
    lines += ["driver    " + d for d in plan["drivers"]]
    lines += ["PROBLEM   " + p for p in plan["problems"]]
    return lines


def render(facts, plan):
    """The report a person reads.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    plan : dict
        ``decide`` output.

    Returns
    -------
    str
        The report.
    """
    meaning = ["  %-7s %s" % item for item in sorted(CHOICE_MEANING.items())]
    return "\n".join(
        ["== davinci install: hardware report"] + _device_lines(facts)
        + ["== run-time libraries the engine can open (if present)"]
        + _library_lines(facts) + ["== plan"] + _plan_lines(plan)
        + ["== run-time choices (--runtimes=local|system|skip, or "
           "--runtime NAME=CHOICE)"] + meaning)


def shell_lines(plan):
    """The variables ``install.sh`` reads (``KEY='value'``, shell-quoted).

    Parameters
    ----------
    plan : dict
        ``decide`` output.

    Returns
    -------
    str
        One assignment per line.
    """
    env, eng = plan["environment"], plan["engine"]
    values = {"ENV_KIND": env["kind"], "PY_VERSION": env["python_version"],
              "PY_PATH": env["python_path"], "ENGINE_KIND": eng["kind"],
              "ENGINE_PATH": eng["path"],
              "BUILD_JOBS": str(plan["build_jobs"]),
              "SYSTEM_PKGS": " ".join(plan["system_packages"]),
              "CONDA_PKGS": " ".join(plan["conda_packages"]),
              "PIP_PKGS": " ".join(plan["pip_packages"]),
              "PROBLEMS": "; ".join(plan["problems"])}
    return "\n".join("%s=%s" % (k, shlex.quote(v))
                     for k, v in sorted(values.items())) + "\n"


def write_preload(prefix, site):
    """Make the environment's own run-time libraries visible to the engine.

    The engine opens ``libOpenCL.so.1`` and the others by name, and the
    dynamic linker does not search the environment's ``lib``. Loading each
    one present there, once, at interpreter start-up makes every later
    open by that name find it. Writes ``_davinci_runtime.py`` and
    ``davinci_runtime.pth`` into ``site``.

    Parameters
    ----------
    prefix : str
        The environment.
    site : str
        Its ``site-packages``.

    Returns
    -------
    list of str
        The libraries listed (may be empty: the files are still written,
        so a re-run removes stale entries).
    """
    names = [n for group in hwdetect.ENGINE_LIBRARIES.values() for n in group]
    paths = [os.path.join(prefix, "lib", n) for n in names
             if os.path.exists(os.path.join(prefix, "lib", n))]
    body = ('"""Written by davinci\'s install.sh: load the environment\'s '
            'run-time libraries."""\nimport ctypes\n\nfor _path in %r:\n'
            '    try:\n        ctypes.CDLL(_path)\n    except OSError:\n'
            '        pass\n' % (paths,))
    with open(os.path.join(site, "_davinci_runtime.py"), "w") as handle:
        handle.write(body)
    with open(os.path.join(site, "davinci_runtime.pth"), "w") as handle:
        handle.write("import _davinci_runtime\n")
    return paths


def _options(args):
    """The plan options from the parsed command line.

    Parameters
    ----------
    args : argparse.Namespace
        ``main``'s arguments.

    Returns
    -------
    dict
        ``decide``'s options.
    """
    runtimes = {}
    if args.runtimes:
        runtimes["*"] = args.runtimes
    for item in args.runtime or []:
        name, _, choice = item.partition("=")
        runtimes[name.strip()] = choice.strip()
    default_prefix = "/opt/davinci" if args.mode == "root" else \
        os.path.expanduser("~/davinci")
    return {"mode": args.mode, "prefix": args.prefix or default_prefix,
            "env": args.env, "python": args.python,
            "runtimes": runtimes, "wheelhouse": args.wheelhouse or "",
            "source": args.source or ""}


def _parser():
    """The command line.

    Returns
    -------
    argparse.ArgumentParser
        ``report`` / ``plan`` / ``preload`` and their options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("report", "plan", "preload"))
    parser.add_argument("--root", default="/", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("user", "root"),
                        default="root" if os.geteuid() == 0 else "user")
    parser.add_argument("--prefix")
    parser.add_argument("--env", choices=("auto", "conda", "venv"),
                        default="auto")
    parser.add_argument("--python", choices=hwdetect.PYTHONS)
    parser.add_argument("--runtimes", choices=("local", "system", "skip"))
    parser.add_argument("--runtime", action="append", metavar="NAME=CHOICE")
    parser.add_argument("--wheelhouse")
    parser.add_argument("--source")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", help="plan: write the shell variables here")
    parser.add_argument("--site", help="preload: the site-packages folder")
    return parser


def main(argv=None):
    """``report``, ``plan`` or ``preload``.

    Parameters
    ----------
    argv : list of str or None
        The arguments (``sys.argv[1:]`` when None).

    Returns
    -------
    int
        0, or 2 when the plan has a problem (``plan`` only).
    """
    args = _parser().parse_args(argv)
    if args.action == "preload":
        for path in write_preload(args.prefix, args.site):
            print("preload   " + path)
        return 0
    facts = hwdetect.detect(hwdetect.System(args.root), args.prefix)
    plan = decide(facts, _options(args))
    if args.interactive and sys.stdin.isatty():
        print(render(facts, plan))
        plan = ask_runtimes(plan, facts)
    if args.json:
        json.dump({"facts": facts, "plan": plan}, sys.stdout, indent=1)
        print()
    else:
        print(render(facts, plan))
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(shell_lines(plan))
    return 2 if args.action == "plan" and plan["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
