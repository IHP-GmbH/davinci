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
"""The install plan: how davinci goes onto this machine, and why.

``python3 installer/plan.py report`` prints the machine, its compute
devices and what each install route would put on it, and installs nothing;
it runs anywhere a Python 3.6+ exists. ``install.sh`` calls ``plan`` (the
same decision, the questions in a terminal, and a file of shell variables),
``profile`` (the machine profile written beside the install) and
``preload`` (make the environment's own run-time libraries visible to the
engine).

THREE ROUTES, the user's choice (``--route``; asked in a terminal, with no
default; ``--yes`` without one takes ``environment``):

* ``environment`` -- everything inside a micromamba environment from
  conda-forge, the compilers included; no root.
* ``system`` -- run as root: the distribution's packages (the newest
  compiler and Python the allowed sources offer) are installed by this
  script, checked, and the engine goes into a venv on that Python.
* ``commands`` -- the same packages, printed as the commands to run with
  sudo; the next run of ``install.sh`` finds them and builds into a venv.

For ``system`` and ``commands`` the packages may come from the enabled
repositories only (``--sources enabled``, the default), plus the
distribution's official optional ones (``official``), plus third-party ones
(``thirdparty``): see ``packages.py``.

ANSWERS can be saved (``--save-config FILE``) and replayed (``--config
FILE``): plain ``key = value`` lines, read by ``read_config`` here and never
run by a shell.
"""

import argparse
import glob
import json
import os
import shlex
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hwdetect  # noqa: E402  (beside this file, not an installed module)
import packages as pkgs  # noqa: E402
from hwdetect import (CHOICE_MEANING, GLIBC_FLOOR, LIBRARY_TITLES,  # noqa: E402
                      RUNTIMES, version_tuple)

ROUTES = ("environment", "system", "commands")
ROUTE_LETTERS = {"a": "environment", "b": "system", "c": "commands"}
ROUTE_TITLES = {
    "environment": "everything in a conda-forge environment made with "
                   "micromamba, compilers included; no root",
    "system": "the distribution's packages, installed by this script "
              "(run it with sudo), then the engine in a venv on that Python",
    "commands": "the same packages as commands you run with sudo; then run "
                "./install.sh again and it builds into a venv",
}
#: The Python of a conda environment when nothing fixes it: the newest the
#: engine supports (conda-forge has it).
DEFAULT_CONDA_PYTHON = hwdetect.PYTHONS[0]
DRIVER_GPUS = ("nvidia", "amdgpu", "i915", "xe")
DEFAULT_CONFIG = os.path.join(
    os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"),
    "davinci", "install.conf")
#: The keys a config file may hold, with their allowed values (None: any
#: text without white space).
CONFIG_KEYS = {"route": ROUTES, "sources": pkgs.SOURCES,
               "opencl": ("include", "skip", "local", "system"),
               "prefix": None, "python": hwdetect.PYTHONS, "march": None,
               "link_bin": None, "engine_gpu": ("off", "auto"),
               "engine_tmp": None, "tune": ("on", "off")}


class ConfigError(ValueError):
    """A config file that cannot be used, with the line at fault."""


def read_config(path):
    """The answers in a config file.

    Parameters
    ----------
    path : str
        The file: ``key = value`` lines; ``#`` starts a comment; blank
        lines are ignored. It is parsed here, never executed.

    Returns
    -------
    dict
        Key -> value.

    Raises
    ------
    ConfigError
        An unknown key, a value not allowed for its key, or a line that is
        not ``key = value``.
    """
    answers = {}
    with open(path) as handle:
        for number, raw in enumerate(handle, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            key, sep, value = line.partition("=")
            key, value = key.strip(), value.strip()
            where = "%s line %d" % (path, number)
            if not sep or not key or not value:
                raise ConfigError("%s: not 'key = value': %s"
                                  % (where, raw.strip()))
            if key not in CONFIG_KEYS:
                raise ConfigError("%s: unknown key %r (known: %s)" % (
                    where, key, ", ".join(sorted(CONFIG_KEYS))))
            allowed = CONFIG_KEYS[key]
            if allowed is not None and value not in allowed:
                raise ConfigError("%s: %s must be one of %s, not %r" % (
                    where, key, "|".join(allowed), value))
            if allowed is None and (len(value.split()) != 1
                                    or "$" in value or "`" in value):
                raise ConfigError("%s: %s must be one word without $ or `"
                                  % (where, key))
            answers[key] = value
    return answers


def write_config(path, answers, inventory=()):
    """Save answers as a config file (``key = value``), with the devices.

    Parameters
    ----------
    path : str
        The file (its folder is made).
    answers : dict
        Key -> value; only ``CONFIG_KEYS`` are written.
    inventory : iterable of dict
        ``device_inventory`` entries, written as comments.
    """
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    lines = ["# davinci install answers, saved %s" % time.strftime(
        "%Y-%m-%d %H:%M %Z"),
        "# replay: ./install.sh --yes --config %s" % path,
        "# keys: route (environment|system|commands), sources "
        "(enabled|official|thirdparty), opencl (include|skip), prefix, "
        "python, march, tune (on|off), link_bin, engine_gpu (off|auto), "
        "engine_tmp (a folder|default)"]
    for key in ("route", "sources", "opencl", "prefix", "python", "march",
                "tune", "link_bin", "engine_gpu", "engine_tmp"):
        if answers.get(key):
            lines.append("%s = %s" % (key, answers[key]))
    if inventory:
        lines.append("# the compute devices seen when these answers were "
                     "saved:")
        for dev in inventory:
            lines.append("#   %s: %s -- %s" % (dev["kind"], dev["name"],
                                               dev["use"]))
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")


def _gpus(facts, vendor=None, with_driver=True):
    """The GPUs that compute, optionally of one vendor and with a driver.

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
            and d.get("compute", True)
            and (vendor is None or d["vendor"] == vendor)
            and (not with_driver or d["driver"] in DRIVER_GPUS)]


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
    return reasons


def _device_runtimes(dev, facts):
    """The user-space run-times present for one device.

    Parameters
    ----------
    dev : dict
        A ``hwdetect.detect_devices`` entry.
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    list of str
        One phrase each.
    """
    libs, icds = facts["libraries"], facts["icds"]
    have = {k for k, v in libs.items() if v["path"]}
    out = []
    names = {"10de": ("nvidia",), "1002": ("amd", "rusticl", "mesa"),
             "8086": ("intel",)}.get(dev["vendor"], ())
    if dev["kind"] == "gpu":
        found = [i for i in icds["opencl"] if any(n in i.lower()
                                                  for n in names)]
        if found:
            out.append("OpenCL driver (%s)" % ", ".join(found))
        if dev["vendor"] == "10de" and "cuda" in have:
            out.append("CUDA driver library")
        if dev["vendor"] == "1002" and facts["rocm"]["version"]:
            out.append("ROCm %s" % facts["rocm"]["version"])
        if dev["vendor"] == "8086" and "intel_gpu_l0" in have:
            out.append("Level Zero GPU driver")
        vk_names = {"10de": ("nvidia",), "1002": ("radeon", "amd"),
                    "8086": ("intel",)}.get(dev["vendor"], ())
        vk = [i for i in icds["vulkan"]
              if any(n in i.lower() for n in vk_names)]
        if vk and "vulkan" in have:
            out.append("Vulkan (%s)" % ", ".join(vk))
    elif dev["kind"] == "npu" and dev["vendor"] == "8086":
        if "intel_npu_umd" in have:
            out.append("NPU user-mode driver (Level Zero)")
        if "openvino" in have:
            out.append("OpenVINO")
    elif dev["kind"] in ("npu", "fpga") and "xrt" in have:
        out.append("XRT")
    return out


def _device_use(dev, facts):
    """Whether this release computes on a device, and how.

    Parameters
    ----------
    dev : dict
        A ``hwdetect.detect_devices`` entry.
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    str
        One sentence: ``used: ...`` or ``detected; not used ...``.
    """
    if dev["kind"] != "gpu":
        return "detected; not used by this release"
    if not dev.get("compute", True):
        return "detected; not used: a display controller only"
    if dev["driver"] not in DRIVER_GPUS:
        return "detected; not used: no compute driver (bound: %s)" % (
            dev["driver"] or "none")
    return ("used by a GPU run (settings.device = \"gpu\"): the OpenCL lane "
            "takes the checks the engine measures faster there; a CPU run "
            "does not use it")


def device_inventory(facts):
    """Every compute device, with its driver, run-times and use.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    list of dict
        ``kind``, ``name``, ``detail``, ``driver``, ``runtimes``, ``use``;
        the CPU first.
    """
    cpu = facts["cpu"]
    out = [{"kind": "cpu", "name": cpu["model"],
            "detail": "%d threads%s, %s" % (
                cpu["threads"], ", %d cores" % cpu["physical_cores"]
                if cpu.get("physical_cores") else "", cpu["level"]),
            "driver": "", "runtimes": [],
            "use": "used: the C++ route answers every command on it"}]
    for dev in facts["devices"]:
        detail = "[%s:%s]" % (dev["vendor"], dev["device"])
        if dev.get("integrated"):
            detail += ", integrated (shares system RAM)"
        elif dev.get("vram_gib"):
            detail += ", %.1f GiB VRAM" % dev["vram_gib"]
        if dev.get("nodes"):
            detail += ", " + " ".join(dev["nodes"])
        out.append({"kind": dev["kind"], "name": dev["name"],
                    "detail": detail, "driver": dev["driver"] or "",
                    "runtimes": _device_runtimes(dev, facts),
                    "use": _device_use(dev, facts)})
    return out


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
    return facts["libraries"][key]["where"]


def _runtime_choice(key, options, route, present):
    """The choice for one run-time: local, system, skip or present.

    Parameters
    ----------
    key : str
        A ``RUNTIMES`` key.
    options : dict
        ``runtimes`` (key or ``"*"`` -> local/system/skip/include).
    route : str
        The route; it decides where an included run-time comes from.
    present : str or None
        Where it already is.

    Returns
    -------
    str
        The choice.
    """
    asked = options["runtimes"].get(key, options["runtimes"].get("*"))
    if asked in ("local", "system", "skip"):
        return asked
    if present and asked != "include":
        return "present"
    # The route decides where an included run-time comes from (the user,
    # W375 Q5): route a from conda-forge into its environment, root or not,
    # --yes or asked; routes b and c from the package manager. Only an
    # explicit --runtimes / --runtime local|system|skip says otherwise.
    return "local" if route == "environment" else "system"


def runtime_plan(facts, options, route):
    """One entry per run-time the hardware can use: choice and packages.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        ``mode``, ``runtimes``.
    route : str
        The route.

    Returns
    -------
    list of dict
        ``key``, ``title``, ``why``, ``choice``, ``present``,
        ``packages`` (for the choice), ``note``.
    """
    manager = facts["build"]["package_manager"]
    env = "conda" if route == "environment" else "venv"
    out = []
    for key, why in needed_runtimes(facts).items():
        spec, present = RUNTIMES[key], _present(key, facts)
        choice = _runtime_choice(key, options, route, present)
        entry = {"key": key, "title": spec["title"], "why": why,
                 "purpose": spec["purpose"], "present": present,
                 "choice": choice, "packages": [], "note": ""}
        if choice == "local":
            entry["packages"] = spec["conda"] if env == "conda" else spec["pip"]
            if not entry["packages"]:
                entry["note"] = ("not on PyPI: a local install needs the "
                                 "environment route")
        elif choice == "system":
            entry["packages"] = spec.get(manager or "", [])
            if not entry["packages"]:
                entry["note"] = ("no %s package for it: choose local, or "
                                 "install it by hand" % (manager or
                                                         "distribution"))
        out.append(entry)
    return out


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
        The newest Python a wheel exists for, or None.
    """
    wheels = _wheels(options)
    return max(wheels, key=version_tuple) if wheels else None


def _engine(facts, options, python_version):
    """The engine: a prebuilt wheel when one fits, else a source build.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        ``wheelhouse``, ``source``.
    python_version : str
        The environment's Python (``"3.12"``), or "" when not known yet.

    Returns
    -------
    dict
        ``kind`` (``wheel`` / ``source``), ``path``, ``why``, ``problem``.
    """
    glibc = version_tuple(facts["os"]["glibc"])
    wheel = _wheels(options).get(python_version)
    fits = facts["os"]["machine"] == "x86_64" and glibc >= GLIBC_FLOOR
    if wheel and fits:
        return {"kind": "wheel", "path": wheel, "problem": None,
                "why": "prebuilt manylinux_2_28 wheel (generic x86-64; "
                "glibc %s)" % facts["os"]["glibc"]}
    why = ("no wheel for Python %s" % (python_version or "?")) if fits else \
        "this machine (%s, glibc %s) takes no manylinux_2_28 wheel" % (
            facts["os"]["machine"], facts["os"]["glibc"])
    source = options.get("source") or ""
    if not source or not os.path.isfile(os.path.join(source, "python",
                                                     "setup.py")):
        return {"kind": "source", "path": source, "why": why,
                "problem": why + ", and no engine source to build"}
    return {"kind": "source", "path": source, "problem": None,
            "why": why + ": source build"}


def build_jobs(facts):
    """Parallel compilers for a source build: 1.5 GiB each, never above CPUs.

    One GiB of the memory is kept free and each compiler is given 1.5 GiB:
    in 4 GiB containers (3.5 GiB left under the limit) two compilers at
    ~1 GiB each were OOM-killed on one image of the 2026-11-23 matrix
    (RHEL UBI 9, GCC 16) while the same two peaked at 2.35 GiB on another;
    1.5 GiB is still an estimate, not a measurement of the largest unit.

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
    quota = facts["cpu"].get("quota_cpus")
    if quota:
        cpus = min(cpus, max(1, int(quota + 0.999)))
    return max(1, min(cpus, int((memory - 1) / 1.5)))


def _overlaps(prefix, source):
    """Whether an environment folder and the engine checkout overlap.

    Parameters
    ----------
    prefix : str
        The environment folder.
    source : str or None
        The engine checkout (or "").

    Returns
    -------
    bool
        True when one is the other or inside it.
    """
    if not source:
        return False
    a = os.path.realpath(prefix).rstrip("/") + "/"
    b = os.path.realpath(source).rstrip("/") + "/"
    return a.startswith(b) or b.startswith(a)


def _default_route(options):
    """The route when none was given: today's behaviour, the environment.

    Parameters
    ----------
    options : dict
        ``route``, ``env`` (the older ``--env`` switch).

    Returns
    -------
    str
        A route.
    """
    if options.get("route"):
        return options["route"]
    if options.get("env") == "venv":
        return "system" if options["mode"] == "root" else "commands"
    return "environment"


def system_packages(facts, options, system, workdir=None):
    """Routes system / commands: the packages, their source and commands.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        ``sources``, ``python``.
    system : hwdetect.System
        The machine (for the package metadata).
    workdir : str or None
        Scratch folder for a private apt metadata read.

    Returns
    -------
    dict
        ``dist``, ``sources``, ``extras`` (repositories to enable, with
        their commands), ``metadata`` (``known``, ``notes``), ``choice``
        (``packages.choose``), ``packages`` (to install), ``missing``
        (not installed yet), ``refresh`` and ``install`` (commands),
        ``problems``.
    """
    dist = pkgs.distro(facts, system)
    sources = options.get("sources") or "enabled"
    if not dist["family"]:
        return {"dist": dist, "sources": sources, "extras": [],
                "metadata": {"known": False, "notes": []},
                "choice": None, "packages": [], "missing": [],
                "refresh": "", "install": "",
                "problems": ["this system's package manager (%s) is not "
                             "supported by routes system and commands: use "
                             "the environment route"
                             % (facts["build"]["package_manager"] or
                                "none found")]}
    extras = pkgs.extra_repositories(dist, sources, system)
    metadata = pkgs.read_metadata(system, dist, extras, workdir)
    choice = pkgs.choose(dist, metadata)
    python = choice["python"]
    if options.get("python") and python \
            and python.get("version") != options["python"]:
        offered = [p for p in pkgs.pythons(dist, metadata["packages"])
                   if p["version"] == options["python"]]
        python = choice["python"] = offered[0] if offered else None
        if python is None:
            choice["problems"].append("Python %s is not offered by these "
                                      "sources" % options["python"])
    wanted = []
    if choice["compiler"]:
        wanted += choice["compiler"]["packages"] + choice["zlib"]
    if python:
        wanted += python["packages"]
    if metadata.get("unread") and choice["problems"]:
        # What the enabled repositories lack, the repositories this source
        # level adds may hold -- but they could not be read without enabling
        # them: not a refusal, an unknown (route b enables them and plans
        # again; route c prints the commands and the next run names them).
        metadata = dict(metadata, known=False, notes=metadata["notes"] + [
            "the enabled repositories lack: %s; whether %s offer it is known "
            "once they are enabled" % ("; ".join(choice["problems"]),
                                       ", ".join(metadata["unread"]))])
    missing = pkgs.missing(wanted, metadata) if metadata["known"] else []
    problems = list(choice["problems"])
    if not metadata["known"]:
        problems = []
    return {"dist": dist, "sources": sources, "extras": extras,
            "metadata": metadata, "choice": choice, "packages": wanted,
            "missing": missing, "refresh": pkgs.refresh_command(dist),
            "install": pkgs.install_command(dist, missing or wanted),
            "problems": problems}


def _prefix_default(options, route):
    """The environment folder when none was given.

    Parameters
    ----------
    options : dict
        ``mode``, ``source``.
    route : str
        The route.

    Returns
    -------
    str
        ``/opt/davinci`` (root, route b) or ``~/davinci``; ``-env`` added
        when that is the engine checkout itself.
    """
    mode = "root" if route == "system" else options["mode"]
    prefix = "/opt/davinci" if mode == "root" \
        else os.path.expanduser("~/davinci")
    if _overlaps(prefix, options.get("source")):
        prefix += "-env"
    return prefix


def engine_defaults(facts, options):
    """The engine's run-time defaults this install proposes (W375 Q3).

    Each is an environment default the engine's settings already read (the
    existing mechanism), written into the environment's start-up preload only
    when the user accepted it in a terminal or a config sets it; ``--yes``
    alone records the proposal and applies nothing.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        ``prefix`` and the answers ``engine_gpu`` / ``engine_tmp``.

    Returns
    -------
    list of dict
        ``key`` (the config key), ``env``, ``value``, ``setting``, ``why``,
        ``applied``.
    """
    out = []
    if not _gpus(facts):
        others = [d for d in facts["devices"]
                  if d["kind"] in ("npu", "accelerator", "fpga")]
        out.append({"key": "engine_gpu", "env": "DAVINCI_GPU", "value": "off",
                    "setting": 'settings.gpu = "off"',
                    "why": "no GPU with a compute driver here%s: the engine "
                    "then opens no device library" % (
                        " (the %s found is not used by this release)"
                        % "/".join(sorted(set(d["kind"] for d in others)))
                        if others else "")})
    storage = facts.get("storage") or {}
    tmp, home = storage.get("tmp") or {}, storage.get("prefix") or {}
    if tmp.get("kind", "").startswith("RAM") \
            and not home.get("kind", "").startswith("RAM"):
        out.append({"key": "engine_tmp", "env": "TMPDIR",
                    "value": os.path.join(options["prefix"], "tmp"),
                    "setting": "the temporary folder (settings.temp_dir "
                    "unset takes it)",
                    "why": "%s is RAM (tmpfs): what is written there takes "
                    "memory" % tmp.get("path", "/tmp")})
    for entry in out:
        answer = options.get(entry["key"]) or ""
        if entry["key"] == "engine_tmp" and answer not in ("", "default"):
            entry["value"] = answer
        entry["applied"] = answer not in ("", "default", "auto")
    return out


def decide(facts, options, system=None, workdir=None):
    """The whole plan.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        ``route``, ``sources``, ``mode``, ``prefix``, ``env``, ``python``,
        ``runtimes``, ``wheelhouse``, ``source``, ``march``, ``tune``,
        ``link_bin``.
    system : hwdetect.System or None
        The machine (routes system / commands read its package metadata).
    workdir : str or None
        Scratch folder.

    Returns
    -------
    dict
        ``options``, ``route``, ``environment``, ``engine``, ``system``
        (routes system / commands), ``runtimes``, ``drivers``,
        ``devices``, ``build_jobs``, ``system_packages``,
        ``conda_packages``, ``pip_packages``, ``decisions``, ``problems``.
    """
    system = system or hwdetect.System()
    route = _default_route(options)
    options = dict(options, route=route)
    if route == "system":
        options["mode"] = "root"
    overlap = False
    if not options.get("prefix"):
        # A clone in the home folder IS ~/davinci: the environment goes beside
        # it, never into the checkout.
        options["prefix"] = _prefix_default(options, route)
    else:
        overlap = _overlaps(options["prefix"], options.get("source"))
    if options.get("link_bin") is None:
        options["link_bin"] = "/usr/local/bin" if options["mode"] == "root" \
            and not options.get("no_link") else ""
    runtimes = runtime_plan(facts, options, route)
    plan = {"options": options, "route": route, "runtimes": runtimes,
            "drivers": driver_findings(facts),
            "devices": device_inventory(facts),
            "build_jobs": build_jobs(facts), "system": None,
            "problems": ["the environment folder %s is the engine checkout "
                         "or inside it (or holds it): give another --prefix"
                         % options["prefix"]] if overlap else []}
    if route == "environment":
        version = options["python"] or _wheel_python(options) \
            or DEFAULT_CONDA_PYTHON
        plan["environment"] = {"kind": "conda", "python_version": version,
                               "python_path": ""}
        if not facts["build"]["fetch"] and not _python_tls():
            plan["problems"].append(
                "no curl, wget or Python with TLS to fetch micromamba")
    else:
        sysplan = system_packages(facts, options, system, workdir)
        plan["system"] = sysplan
        python = (sysplan["choice"] or {}).get("python") or {}
        plan["environment"] = {"kind": "venv",
                               "python_version": python.get("version", ""),
                               "python_path": "/usr/bin/" + python["exe"]
                               if python else ""}
        plan["problems"] += sysplan["problems"]
    plan["engine"] = _engine(facts, options,
                             plan["environment"]["python_version"])
    if plan["engine"]["problem"] and (route == "environment" or
                                      plan["environment"]["python_version"]):
        plan["problems"].append(plan["engine"]["problem"])
    if facts["os"]["machine"] != "x86_64":
        plan["problems"].append("only Linux x86-64 is supported")
    _collect_packages(plan)
    memory = _memory_problem(facts, plan)
    if memory:
        plan["problems"].append(memory)
    plan["engine_defaults"] = engine_defaults(facts, options)
    plan["decisions"] = decisions(facts, plan)
    return plan


#: The least memory a source build is started with: one compile of the
#: Cython-generated kernel module was killed for memory in a 4 GiB container
#: even with one compiler (GCC 16, RHEL UBI 9, 2026-11-23 container matrix)
#: and passed in 6 GiB. The user's ruling: "6 GiB minimum".
BUILD_MEMORY_GIB = 6.0


def build_memory_gib(facts):
    """The memory a source build may use: the machine's, or its cgroup limit.

    Limits, not what happens to be free at this moment: the smaller of the
    machine's total and the tightest memory limit on this process's control
    groups (a container's ``--memory``).

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    float
        GiB.
    """
    memory = facts["memory"]
    total = memory["total_gib"] or 0.0
    cap = memory.get("cgroup_max_gib")
    return min(total, cap) if cap is not None and total else (cap or total)


def _memory_problem(facts, plan):
    """A source build on less memory than one compile has been seen to need.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    plan : dict
        The plan (its engine and options).

    Returns
    -------
    str or None
        The reason to stop before building, or None.
    """
    if plan["engine"]["kind"] != "source" or plan["engine"]["problem"]:
        return None
    room = build_memory_gib(facts)
    if room >= BUILD_MEMORY_GIB:
        return None
    memory = facts["memory"]
    where = "this machine has %.1f GiB" % memory["total_gib"]
    if memory.get("cgroup_max_gib") is not None:
        where += ", its control group (container) allows %.1f GiB" \
            % memory["cgroup_max_gib"]
    wheels = sorted(_wheels(plan["options"]), key=version_tuple)
    if wheels:
        alternative = "or install the bundled wheel instead of building: " \
            "--python %s" % wheels[-1]
    else:
        alternative = "or install from a release bundle, whose prebuilt " \
            "wheels need no build"
    return ("a source build needs at least %.0f GiB of memory and gets "
            "%.1f GiB here (%s): give it more memory, %s" % (
                BUILD_MEMORY_GIB, room, where, alternative))


def _python_tls():
    """Whether this Python can fetch over HTTPS (``ssl`` imports).

    Returns
    -------
    bool
        True when urllib can download micromamba.
    """
    try:
        import ssl  # noqa: F401  (only whether it imports)
    except ImportError:
        return False
    return True


def _collect_packages(plan):
    """Gather the package lists ``install.sh`` installs, by installer.

    Parameters
    ----------
    plan : dict
        The plan, changed in place.
    """
    system, conda, pip = [], [], []
    env_kind = plan["environment"]["kind"]
    for entry in plan["runtimes"]:
        target = {"system": system, "local": conda if env_kind == "conda"
                  else pip}.get(entry["choice"])
        if target is not None:
            target += [p for p in entry["packages"] if p not in target]
    if env_kind == "conda":
        if plan["engine"]["kind"] == "source" and not plan["engine"]["problem"]:
            conda += [p for p in ("cxx-compiler", "zlib") if p not in conda]
        if any(e["key"] == "opencl" and e["choice"] == "local"
               for e in plan["runtimes"]):
            conda.append("ocl-icd-system")
    elif plan["system"]:
        build = plan["system"]["packages"]
        if plan["engine"]["kind"] == "wheel" and plan["system"]["choice"] \
                and plan["system"]["choice"]["python"]:
            build = plan["system"]["choice"]["python"]["packages"]
        system = [p for p in build if p not in system] + system
    plan.update(system_packages=system, conda_packages=conda,
                pip_packages=pip)


def decisions(facts, plan):
    """Each setting this install chooses, with the fact and the rule.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    plan : dict
        The plan (without ``decisions``).

    Returns
    -------
    list of dict
        ``setting``, ``value``, ``fact``, ``rule``.
    """
    cpu, mem = facts["cpu"], facts["memory"]
    out = []
    route = plan["route"]
    out.append({"setting": "route", "value": route, "fact": "your answer "
                "(--route, the config, or the question); --yes alone: "
                "environment", "rule": "the user chooses"})
    env = plan["environment"]
    if route == "environment":
        out.append({"setting": "Python", "value": env["python_version"],
                    "fact": "the wheels in the bundle" if _wheels(
                        plan["options"]) else "none needed",
                    "rule": "the newest the engine supports (3.10-3.14), "
                    "unless a bundled wheel fixes it"})
        if plan["engine"]["kind"] == "source":
            out.append({"setting": "compiler", "value": "conda-forge "
                        "cxx-compiler (its newest GCC)", "fact": "-",
                        "rule": "everything inside the environment"})
    elif plan["system"] and plan["system"]["choice"]:
        choice = plan["system"]["choice"]
        comp, py = choice["compiler"], choice["python"]
        out.append({"setting": "packages from",
                    "value": plan["system"]["sources"],
                    "fact": "your answer; --yes alone: enabled",
                    "rule": "the user chooses"})
        if comp:
            out.append({"setting": "compiler", "value": "%s %s" % (
                comp["packages"][0], comp.get("version", "")),
                "fact": "%s metadata: %s" % (plan["system"]["dist"]["manager"],
                                             comp.get("origin") or "?"),
                "rule": "the newest GCC >= %d the allowed sources offer"
                % pkgs.GCC_FLOOR})
        if py:
            out.append({"setting": "Python", "value": "%s (%s)" % (
                py["version"], " ".join(py["packages"])),
                "fact": "%s metadata: %s" % (plan["system"]["dist"]["manager"],
                                             py.get("origin") or "?"),
                "rule": "the newest 3.10-3.14 with headers and venv the "
                "allowed sources offer"})
    if plan["engine"]["kind"] == "source":
        march = plan["options"].get("march") or "native"
        out.append({"setting": "build target", "value": "-march=%s" % march,
                    "fact": "this CPU: %s (%s)" % (cpu["level"], " ".join(
                        f for f in cpu["flags"] if f != "hypervisor") or "-"),
                    "rule": "every source build targets the CPU it runs on "
                    "(native); a wheel is generic"})
        if plan["options"].get("tune"):
            out.append({"setting": "tuned build", "value": "on (DAVINCI_TUNE=1)",
                        "fact": "this CPU by name, link-time optimisation with "
                        "its jobs from this machine's measured LTO memory "
                        "(installer/ltomem.py; the first tuned build: every "
                        "usable CPU, and measured), "
                        "-fno-semantic-interposition -fno-plt "
                        "-fno-math-errno",
                        "rule": "--tune: same answers (-ffp-contract=off "
                        "kept), measured before it becomes the default"})
        out.append({"setting": "compilers at once",
                    "value": str(plan["build_jobs"]),
                    "fact": "%.1f GiB available%s, %d usable CPUs" % (
                        mem["available_gib"], "" if mem.get("limit_gib")
                        is None else " (%.1f under the cgroup limit)"
                        % mem["limit_gib"], cpu.get("usable_threads")
                        or cpu["threads"]),
                    "rule": "one per 1.5 GiB available after 1 GiB kept "
                    "free, at most one per CPU (an estimate, not measured "
                    "for this release)"})
    else:
        out.append({"setting": "engine", "value": "the wheel",
                    "fact": plan["engine"]["why"],
                    "rule": "a wheel is generic x86-64 (no -march)"})
    for entry in plan["runtimes"]:
        out.append({"setting": entry["key"], "value": entry["choice"],
                    "fact": entry["why"], "rule": "offered only for a "
                    "device this release uses (a GPU with its driver)"})
    if not plan["runtimes"]:
        out.append({"setting": "opencl", "value": "not offered",
                    "fact": "no GPU with a compute driver",
                    "rule": "offered only for a device this release uses"})
    for entry in plan.get("engine_defaults", []):
        out.append({"setting": entry["env"],
                    "value": "%s (%s)" % (entry["value"], "applied"
                                          if entry["applied"] else
                                          "proposed, not applied"),
                    "fact": entry["why"],
                    "rule": "a default for %s, set only when the user "
                    "accepts it (asked in a terminal, or %s in --config)"
                    % (entry["setting"], entry["key"])})
    out.append({"setting": "engine threads, memory budget, devices",
                "value": "decided by the engine at each run",
                "fact": "the engine's own machine probe (davinci.machine)",
                "rule": "threads: usable CPUs less a service reserve, less "
                "a third of the idle budget; memory: what the process may "
                "take within its cgroup (recorded after the install in "
                "machine-profile.json)"})
    return out


def recorded_only(facts):
    """Facts this release records and reports but decides nothing from.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.

    Returns
    -------
    list of str
        One line each.
    """
    cpu, mem = facts["cpu"], facts["memory"]
    out = ["caches %s; NUMA nodes %s; frequency %s" % (
        ", ".join("%s %d KiB" % kv for kv in sorted(
            cpu.get("caches_kib", {}).items())) or "?",
        cpu.get("numa_nodes") or "?",
        "%s-%s MHz" % (cpu.get("base_mhz") or "?", cpu.get("max_mhz"))
        if cpu.get("max_mhz") else "not exposed")]
    hp = mem.get("hugepages") or {}
    modules = mem.get("modules")
    out.append("huge pages %s x %s KiB, transparent %s; memory modules %s" % (
        hp.get("count"), hp.get("size_kib"), hp.get("transparent"),
        ("%d x %s at %s MT/s, %s channels" % (
            modules["count"], modules["type"], modules["speed_mts"]
            or "?", modules["channels"] or "?")) if modules
        else "unknown (needs root)"))
    for role, info in sorted((facts.get("storage") or {}).items()):
        out.append("storage %s: %s" % (role, _storage_text(info)))
    for dev in facts["devices"]:
        if dev["kind"] != "gpu" or dev["driver"] not in DRIVER_GPUS:
            out.append("%s %s: %s" % (dev["kind"], dev["name"],
                                      _device_use(dev, facts)))
    return out


def _storage_text(info):
    """One storage entry as text.

    Parameters
    ----------
    info : dict
        A ``hwdetect.detect_storage`` entry.

    Returns
    -------
    str
        Path, file system, kind, free space and reliability.
    """
    return "%s: %s on %s, %s GiB free%s" % (
        info["path"], info["fs"], info["kind"],
        "?" if info.get("free_gib") is None else info["free_gib"],
        "" if info.get("reliable", True) else " (not reliable here)")


def _machine_lines(facts):
    """The machine part of the report.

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
    virt = (facts.get("virtualization") or {}).get("vm")
    where = ""
    if virt:
        where = "; a virtual machine (%s): some facts below are the " \
            "hypervisor's" % virt
    if osf["container"]:
        where += "; in a %s container" % osf["container"]
    lines = ["machine   %s, %s, kernel %s, glibc %s%s" % (
        osf["pretty"], osf["machine"], osf["kernel"], osf["glibc"], where)]
    cores = ""
    if cpu.get("physical_cores"):
        cores = ", %d cores" % cpu["physical_cores"]
    if (cpu.get("sockets") or 1) > 1:
        cores += ", %d sockets" % cpu["sockets"]
    lines.append("cpu       %s: %d threads%s; %s (%s); this process may use "
                 "%d%s" % (cpu["model"], cpu["threads"], cores, cpu["level"],
                           " ".join(f for f in cpu["flags"]
                                    if f != "hypervisor") or "-",
                           cpu.get("usable_threads") or cpu["threads"],
                           "" if cpu.get("quota_cpus") is None else
                           " (cgroup quota %s CPUs)" % cpu["quota_cpus"]))
    lines.append("memory    %.1f GiB, %.1f GiB available%s" % (
        mem["total_gib"], mem["available_gib"],
        "" if mem.get("limit_gib") is None
        else ", %.1f GiB left under this control group's limit"
        % mem["limit_gib"]))
    for role, info in sorted((facts.get("storage") or {}).items()):
        lines.append("storage   %-6s %s" % (role, _storage_text(info)))
    return lines


def _device_lines(facts):
    """The compute devices: what this release uses, and what it does not.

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
    for dev in device_inventory(facts):
        text = "%-9s %s %s" % (dev["kind"], dev["name"], dev["detail"]) \
            if dev["kind"] != "cpu" else "%-9s %s: %s" % (
                dev["kind"], dev["name"], dev["detail"])
        if dev["kind"] != "cpu":
            text += ", driver %s" % (dev["driver"] or "NONE")
            text += "; run-times: %s" % (", ".join(dev["runtimes"]) or "none")
        lines.append(text)
        lines.append("          -> " + dev["use"])
    if not facts["devices"]:
        lines.append("          (no GPU, NPU or accelerator on the PCI bus)")
    if facts["nvidia"]["driver"]:
        lines.append("nvidia    driver %s; %s" % (facts["nvidia"]["driver"], (
            "; ".join("%s %s cc %s" % (g["name"], g["memory"],
                                       g["compute_cap"])
                      for g in facts["nvidia"]["gpus"]) or "nvidia-smi absent")))
    return lines


def _library_lines(facts):
    """The run-time libraries found on the machine.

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
        lines.append("  %-28s %s" % (LIBRARY_TITLES.get(key, key),
                                     hit["path"] or "-"))
    icds = facts["icds"]
    lines.append("  %-28s %s" % ("OpenCL drivers (ICDs)",
                                 ", ".join(icds["opencl"]) or "-"))
    lines.append("  %-28s %s" % ("Vulkan drivers (ICDs)",
                                 ", ".join(icds["vulkan"]) or "-"))
    rocm = facts["rocm"]
    lines.append("  %-28s %s%s" % ("ROCm", rocm["version"] or "-",
                                   ", /dev/kfd" if rocm["kfd"] else ""))
    return lines


def _system_lines(sysplan, indent="          "):
    """Routes system / commands: the packages and where they come from.

    Parameters
    ----------
    sysplan : dict
        ``system_packages`` output.
    indent : str
        Continuation indent.

    Returns
    -------
    list of str
        Report lines.
    """
    lines = []
    for extra in sysplan["extras"]:
        lines.append("%sadds %s" % (indent, extra["name"]))
    choice = sysplan["choice"]
    if not sysplan["metadata"]["known"]:
        lines += [indent + "UNKNOWN: " + n for n in sysplan["metadata"]["notes"]]
        if choice is None:
            return lines
        lines.append(indent + "packages (versions unknown): %s"
                     % " ".join(sysplan["dist"]["family"] == "apt"
                                and ["g++", "zlib1g-dev", "python3.X",
                                     "python3.X-dev", "python3.X-venv"]
                                or ["gcc-c++ or gcc-toolset-N-gcc-c++",
                                    "zlib-devel", "python3.X",
                                    "python3.X-devel"]))
        return lines
    lines += [indent + "note: " + n for n in sysplan["metadata"]["notes"]]
    if choice and choice["compiler"]:
        comp = choice["compiler"]
        lines.append("%scompiler %s %s (%s)%s" % (
            indent, comp["packages"][0], comp.get("version", ""),
            comp.get("origin") or "?", "; " + comp["enable"]
            if comp["enable"] else ""))
    if choice and choice["python"]:
        py = choice["python"]
        lines.append("%sPython   %s: %s %s (%s)" % (
            indent, py["version"], " ".join(py["packages"]), py.get("full"),
            py.get("origin") or "?"))
    if sysplan["packages"]:
        lines.append("%sinstall  %s%s" % (
            indent, sysplan["install"], "" if sysplan["missing"] else
            "  (all installed already)"))
    lines += [indent + "MISSING: " + p for p in sysplan["problems"]]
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
    route = plan["route"]
    lines = ["route     (%s) %s: %s" % (
        "abc"[ROUTES.index(route)], route, ROUTE_TITLES[route]),
        "install   %s (%s, Python %s)%s" % (
            opt["prefix"], env["kind"], env["python_version"] or "?",
            "; commands linked into " + opt["link_bin"]
            if opt.get("link_bin") else "")]
    if plan["system"]:
        lines.append("packages  from %s (%s)" % (
            plan["system"]["sources"],
            pkgs.SOURCE_TITLES[plan["system"]["sources"]]))
        lines += _system_lines(plan["system"])
    elif plan["conda_packages"] or route == "environment":
        lines.append("conda     python=%s pip %s  (conda-forge picks the "
                     "newest versions at install)" % (
                         env["python_version"],
                         " ".join(plan["conda_packages"])))
    lines.append("engine    %s: %s" % (eng["kind"], eng["why"]))
    if eng["kind"] == "source":
        lines.append("build     -march=%s%s, %d parallel compilers" % (
            opt.get("march") or "native",
            ", tuned" if opt.get("tune") else "", plan["build_jobs"]))
    for entry in plan["runtimes"]:
        state = entry["choice"] if not entry["present"] or \
            entry["choice"] != "present" else "present (%s)" % entry["present"]
        lines.append("runtime   %-11s %-8s %s%s" % (
            entry["key"], state, " ".join(entry["packages"]),
            " -- " + entry["note"] if entry["note"] else ""))
    if not plan["runtimes"]:
        lines.append("runtime   none: no GPU the engine can open here")
    for entry in plan.get("engine_defaults", []):
        lines.append("default   %s=%s: %s -- %s" % (
            entry["env"], entry["value"], "applied" if entry["applied"]
            else "proposed, not applied (accept it in a terminal, or %s in "
            "--config)" % entry["key"], entry["why"]))
    lines += ["driver    " + d for d in plan["drivers"]]
    lines += ["PROBLEM   " + p for p in plan["problems"]]
    return lines


def _decision_lines(plan):
    """The decisions table.

    Parameters
    ----------
    plan : dict
        ``decide`` output.

    Returns
    -------
    list of str
        Report lines.
    """
    lines = []
    for row in plan["decisions"]:
        lines.append("  %-20s %s" % (row["setting"], row["value"]))
        lines.append("  %-20s   from: %s; rule: %s" % ("", row["fact"],
                                                       row["rule"]))
    return lines


def render(facts, plan, machine=True):
    """The plan a person reads (``--dry-run`` and before installing).

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    plan : dict
        ``decide`` output.
    machine : bool
        Start with the machine and its devices (an interactive run has
        shown them before the questions).

    Returns
    -------
    str
        The text.
    """
    head = ["== davinci install: this machine"] + _machine_lines(facts) \
        + ["== compute devices (what this release uses)"] \
        + _device_lines(facts) if machine else []
    return "\n".join(head + ["== plan"] + _plan_lines(plan)
                     + ["== settings chosen, and why"]
                     + _decision_lines(plan))


def routes_report(facts, options, system, workdir=None):
    """What each route would install here (``--report``).

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        The options (``route`` and ``sources`` are varied).
    system : hwdetect.System
        The machine.
    workdir : str or None
        Scratch folder.

    Returns
    -------
    list of str
        Report lines.
    """
    lines = []
    env = decide(facts, dict(options, route="environment"), system, workdir)
    lines.append("(a) environment -> %s: conda-forge python=%s pip %s "
                 "(conda-forge picks the newest versions at install); "
                 "engine: %s" % (
                     env["options"]["prefix"],
                     env["environment"]["python_version"],
                     " ".join(env["conda_packages"]), env["engine"]["kind"]))
    if env["engine"]["kind"] == "source":
        lines.append("          build -march=%s%s, %d parallel compilers" % (
            options.get("march") or "native",
            ", tuned" if options.get("tune") else "", env["build_jobs"]))
    lines.append("(b) system      -> /opt/davinci (sudo ./install.sh), and "
                 "(c) commands -> ~/davinci; packages per source:")
    seen = None
    for sources in pkgs.SOURCES:
        sysplan = system_packages(facts, dict(options, sources=sources),
                                  system, workdir)
        key = json.dumps([sysplan["packages"], sysplan["metadata"]["known"],
                          [e["name"] for e in sysplan["extras"]]])
        lines.append("    %-10s %s" % (sources, pkgs.SOURCE_TITLES[sources]))
        if key == seen:
            lines.append("               (the same: nothing more to add here)")
            continue
        seen = key
        lines += _system_lines(sysplan, indent="               ")
        if not sysplan["dist"]["family"]:
            lines += ["               " + p for p in sysplan["problems"]]
            break
    return lines


def render_report(facts, options, system, workdir=None):
    """The full ``--report``: the machine, the devices, every route.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        The options.
    system : hwdetect.System
        The machine.
    workdir : str or None
        Scratch folder.

    Returns
    -------
    str
        The report.
    """
    plan = decide(facts, dict(options, route="environment"), system, workdir)
    return "\n".join(
        ["== davinci install: this machine"] + _machine_lines(facts)
        + ["== compute devices (what this release uses)"]
        + _device_lines(facts)
        + ["== compute run-times found"] + _library_lines(facts)
        + ["== recorded, not used to decide anything in this release"]
        + ["  " + line for line in recorded_only(facts)]
        + ["== what each route would install here"]
        + routes_report(facts, options, system, workdir)
        + ["== settings an install chooses (route a shown)"]
        + _decision_lines(plan)
        + ["PROBLEM   " + p for p in plan["problems"]]
        + ["== run-time choices (--runtimes=local|system|skip, or "
           "--runtime NAME=CHOICE)"]
        + ["  %-7s %s" % item for item in sorted(CHOICE_MEANING.items())])


def _ask_choice(ask, say, prompt, choices, default=None):
    """Ask until the answer is one of ``choices`` (or blank with a default).

    Parameters
    ----------
    ask, say : callable
        Input and output.
    prompt : str
        The question.
    choices : dict
        Accepted answer -> value.
    default : str or None
        The value for a blank answer; None: a blank is asked again.

    Returns
    -------
    str
        The value.
    """
    while True:
        try:
            reply = ask(prompt).strip().lower()
        except EOFError:
            raise SystemExit("install.sh: no answer (end of input)")
        if not reply and default is not None:
            return default
        if reply in choices:
            return choices[reply]
        say("  please answer one of: %s" % ", ".join(sorted(choices)))


def ask_questions(facts, options, system, ask=input, say=print,
                  workdir=None):
    """The questions of an interactive run: route, sources, run-times.

    A question answered by a flag or the config is not asked.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        The options so far; ``answered`` lists what flags or a config set.
    system : hwdetect.System
        The machine.
    ask, say : callable
        Input and output (the tests pass their own).
    workdir : str or None
        Scratch folder.

    Returns
    -------
    dict
        The options with the answers.
    """
    options = dict(options)
    answered = set(options.get("answered", ()))
    if "route" not in answered:
        say("\nHow should davinci be installed? (there is no default)")
        for letter, route in sorted(ROUTE_LETTERS.items()):
            say("  %s) %-11s %s" % (letter, route, ROUTE_TITLES[route]))
        for line in _recommendation(facts, options, system, workdir):
            say("  " + line)
        choices = dict(ROUTE_LETTERS)
        choices.update({r: r for r in ROUTES})
        options["route"] = _ask_choice(ask, say, "route [a/b/c]: ", choices)
        if options["route"] == "system" and facts["euid"] != 0 \
                and not options.get("dry_run"):
            say("  route b installs system packages: run it as root "
                "(sudo ./install.sh), or choose c to get the commands")
            options["route"] = _ask_choice(ask, say, "route [a/b/c]: ",
                                           choices)
    if options["route"] in ("system", "commands") \
            and "sources" not in answered:
        say("\nWhere may the packages come from?")
        dist = pkgs.distro(facts, system)
        for number, sources in enumerate(pkgs.SOURCES, 1):
            names = ", ".join(e["name"] for e in pkgs.extra_repositories(
                dist, sources, system)) or "nothing to add here"
            say("  %d) %-10s %s%s" % (number, sources,
                                      pkgs.SOURCE_TITLES[sources],
                                      "" if number == 1 else
                                      " (%s)" % names))
        options["sources"] = _ask_choice(
            ask, say, "sources [1/2/3, default 1]: ",
            {"1": "enabled", "2": "official", "3": "thirdparty",
             "enabled": "enabled", "official": "official",
             "thirdparty": "thirdparty"}, default="enabled")
    runtimes = dict(options.get("runtimes") or {})
    for key, why in needed_runtimes(facts).items():
        if key in runtimes or "*" in runtimes or "opencl" in answered \
                or _present(key, facts):
            continue
        spec = RUNTIMES[key]
        say("\n%s -- %s (%s)" % (spec["title"], spec["purpose"], why))
        runtimes[key] = _ask_choice(ask, say, "  include it? [Y/n]: ", {
            "y": "include", "yes": "include", "n": "skip", "no": "skip"},
            default="include")
    options["runtimes"] = runtimes
    route = options.get("route") or _default_route(options)
    settled = dict(options, prefix=options.get("prefix")
                   or _prefix_default(options, route))
    for entry in engine_defaults(facts, settled):
        if entry["key"] in answered or options.get(entry["key"]):
            continue
        say("\nA default for the engine: %s=%s, %s -- %s" % (
            entry["env"], entry["value"], entry["setting"], entry["why"]))
        accept = _ask_choice(ask, say, "  use it? [Y/n]: ", {
            "y": True, "yes": True, "n": False, "no": False}, default=True)
        options[entry["key"]] = entry["value"] if accept else (
            "auto" if entry["key"] == "engine_gpu" else "default")
    return options


def _recommendation(facts, options, system, workdir):
    """A recommendation for the route question, from the machine.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    options : dict
        The options.
    system : hwdetect.System
        The machine.
    workdir : str or None
        Scratch folder.

    Returns
    -------
    list of str
        Lines.
    """
    sysplan = system_packages(facts, dict(options, sources="enabled"),
                              system, workdir)
    choice = sysplan["choice"]
    if not sysplan["dist"]["family"]:
        return ["recommended here: a (this package manager is not "
                "supported by b and c)"]
    if not sysplan["metadata"]["known"]:
        return ["b and c read the package lists first (%s)"
                % "; ".join(sysplan["metadata"]["notes"])]
    if sysplan["problems"]:
        return ["the enabled repositories cannot build davinci here (%s):"
                % "; ".join(sysplan["problems"]),
                "recommended: a, or b/c with wider package sources"]
    comp, py = choice["compiler"], choice["python"]
    return ["the enabled repositories offer %s %s and Python %s: a, b and "
            "c all work here; a needs no root" % (
                comp["packages"][0], comp.get("version", ""),
                py["version"])]


def shell_lines(plan, answers_path=""):
    """The variables ``install.sh`` reads (shell-quoted; arrays for lists).

    Parameters
    ----------
    plan : dict
        ``decide`` output.
    answers_path : str
        Where the effective answers were written.

    Returns
    -------
    str
        One assignment per line.
    """
    env, eng, opt = plan["environment"], plan["engine"], plan["options"]
    sysplan = plan["system"] or {}
    choice = sysplan.get("choice") or {}
    comp = choice.get("compiler") or {}
    values = {"ROUTE": plan["route"], "MODE": opt["mode"],
              "PREFIX": opt["prefix"], "LINK_BIN": opt.get("link_bin") or "",
              "ENV_KIND": env["kind"], "PY_VERSION": env["python_version"],
              "PY_PATH": env["python_path"], "ENGINE_KIND": eng["kind"],
              "ENGINE_PATH": eng["path"],
              "BUILD_JOBS": str(plan["build_jobs"]),
              "MARCH": opt.get("march") or "native",
              "TUNE": "1" if opt.get("tune") else "0",
              "SYSTEM_PKGS": " ".join(plan["system_packages"]),
              "MISSING_PKGS": " ".join(sysplan.get("missing") or []),
              "META_KNOWN": "1" if (sysplan.get("metadata") or {}).get(
                  "known", True) else "0",
              "PKG_FAMILY": (sysplan.get("dist") or {}).get("family") or "",
              "REFRESH_CMD": sysplan.get("refresh", ""),
              "INSTALL_CMD": sysplan.get("install", ""),
              "BUILD_CC": comp.get("cc", ""), "BUILD_CXX": comp.get("cxx", ""),
              "TOOLSET_ENABLE": comp.get("enable", ""),
              "CONDA_PKGS": " ".join(plan["conda_packages"]),
              "PIP_PKGS": " ".join(plan["pip_packages"]),
              "ANSWERS": answers_path,
              "PROBLEMS": "; ".join(plan["problems"])}
    lines = ["%s=%s" % (k, shlex.quote(v)) for k, v in sorted(values.items())]
    repo = [c for e in sysplan.get("extras") or [] for c in e["commands"]]
    seen = []
    for command in repo:
        if command not in seen:
            seen.append(command)
    lines.append("REPO_CMDS=(%s)" % " ".join(shlex.quote(c) for c in seen))
    extras = sysplan.get("extras") or []
    lines.append("REPO_NAMES=(%s)" % " ".join(shlex.quote(e["name"])
                                              for e in extras))
    lines.append("REPO_UNDO=(%s)" % " ".join(shlex.quote(e.get("undo", ""))
                                             for e in extras))
    lines.append("ENGINE_ENV=(%s)" % " ".join(
        shlex.quote("%s=%s" % (e["env"], e["value"]))
        for e in plan.get("engine_defaults", []) if e["applied"]))
    return "\n".join(lines) + "\n"


def answers_of(plan):
    """The answers a plan was made with, as config keys.

    Parameters
    ----------
    plan : dict
        ``decide`` output.

    Returns
    -------
    dict
        ``route``, ``sources``, ``opencl``, ``prefix``, ``python``,
        ``march``, ``tune``, ``link_bin``.
    """
    opt = plan["options"]
    out = {"route": plan["route"], "prefix": opt["prefix"],
           "march": opt.get("march") or "native"}
    if opt.get("tune"):
        out["tune"] = "on"
    if plan["route"] != "environment":
        out["sources"] = plan["system"]["sources"]
    if opt.get("python"):
        out["python"] = opt["python"]
    if opt.get("link_bin"):
        out["link_bin"] = opt["link_bin"]
    for entry in plan["runtimes"]:
        if entry["key"] == "opencl":
            out["opencl"] = "skip" if entry["choice"] == "skip" else "include"
    for key in ("engine_gpu", "engine_tmp"):
        if opt.get(key):
            out[key] = opt[key]
    return out


def read_snapshot(path):
    """A system snapshot ``install.sh`` took: repository files and packages.

    Parameters
    ----------
    path : str
        Lines ``file <sha256> <path>`` and ``pkg <name>``.

    Returns
    -------
    dict
        ``files`` (path -> sha256) and ``packages`` (a set of names).
    """
    files, packages = {}, set()
    with open(path) as handle:
        for line in handle:
            parts = line.split()
            if len(parts) == 3 and parts[0] == "file":
                files[parts[2]] = parts[1]
            elif len(parts) == 2 and parts[0] == "pkg":
                packages.add(parts[1])
    return {"files": files, "packages": packages}


def change_report(before, after, plan):
    """What route b changed before it had to stop, and how to undo it (Q4).

    Parameters
    ----------
    before, after : dict
        ``read_snapshot`` of the system before the repositories were enabled
        and after the stop.
    plan : dict
        The plan (its repositories, their undo commands, the manager).

    Returns
    -------
    list of str
        Report lines: the repository files added, changed and removed, the
        packages installed, and the commands that undo it.
    """
    files_b, files_a = before["files"], after["files"]
    added = sorted(set(files_a) - set(files_b))
    changed = sorted(f for f in set(files_a) & set(files_b)
                     if files_a[f] != files_b[f])
    removed = sorted(set(files_b) - set(files_a))
    packages = sorted(after["packages"] - before["packages"])
    sysplan = plan.get("system") or {}
    dist = sysplan.get("dist") or {}
    undo = [e["undo"] for e in sysplan.get("extras") or [] if e.get("undo")]
    lines = ["== what route b changed before it stopped"]
    if not (added or changed or removed or packages):
        return lines + ["  nothing"]
    for title, items in (("repository files added", added),
                         ("repository files changed", changed),
                         ("repository files removed", removed),
                         ("packages installed", packages)):
        if items:
            lines.append("  %s: %s" % (title, " ".join(items)))
    lines.append("== to undo it (as root)")
    lines += ["  " + command for command in undo]
    left = [p for p in packages if not any(p in c.split() for c in undo)]
    if left:
        remover = "apt-get remove -y" if dist.get("family") == "apt" \
            else "%s remove -y" % (dist.get("manager") or "dnf")
        lines.append("  %s %s" % (remover, " ".join(left)))
    if dist.get("family") == "apt":
        lines.append("  apt-get update")
    return lines


def write_profile(path, facts, plan, engine=None):
    """The machine profile beside the install: facts, devices, decisions.

    Parameters
    ----------
    path : str
        ``<prefix>/machine-profile.json``.
    facts : dict
        ``hwdetect.detect`` output.
    plan : dict
        ``decide`` output.
    engine : dict or None
        What the installed engine's own probe picked (threads, memory
        budget, devices), from ``install.sh``'s verify step.
    """
    profile = {"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "route": plan["route"], "answers": answers_of(plan),
               "devices": plan["devices"], "decisions": plan["decisions"],
               "engine_defaults": plan.get("engine_defaults", []),
               "recorded_only": recorded_only(facts),
               "engine": engine, "facts": facts}
    with open(path, "w") as handle:
        json.dump(profile, handle, indent=1, sort_keys=True)
        handle.write("\n")


def write_preload(prefix, site, env=()):
    """Make the environment's own run-time libraries visible to the engine.

    The engine opens ``libOpenCL.so.1`` and the others by name, and the
    dynamic linker does not search the environment's ``lib``. Loading each
    one present there, once, at interpreter start-up makes every later
    open by that name find it. Writes ``_davinci_runtime.py`` and
    ``davinci_runtime.pth`` into ``site``.

    The engine's run-time defaults the user accepted (``env``) are set
    there too, with ``os.environ.setdefault``: the engine's settings read
    them as they read any environment default, and a value set in the
    environment still wins.

    Parameters
    ----------
    prefix : str
        The environment.
    site : str
        Its ``site-packages``.
    env : iterable of str
        ``NAME=VALUE`` defaults.

    Returns
    -------
    list of str
        The libraries listed (may be empty: the files are still written,
        so a re-run removes stale entries).
    """
    names = [n for group in hwdetect.ENGINE_LIBRARIES.values() for n in group]
    paths = [os.path.join(prefix, "lib", n) for n in names
             if os.path.exists(os.path.join(prefix, "lib", n))]
    defaults = [item.partition("=")[::2] for item in env]
    body = ('"""Written by davinci\'s install.sh: load the environment\'s '
            'run-time libraries and set the defaults accepted at install."""'
            '\nimport ctypes\nimport os\n\nfor _name, _value in %r:\n'
            '    os.environ.setdefault(_name, _value)\n\nfor _path in %r:\n'
            '    try:\n        ctypes.CDLL(_path)\n    except OSError:\n'
            '        pass\n' % (defaults, paths))
    with open(os.path.join(site, "_davinci_runtime.py"), "w") as handle:
        handle.write(body)
    with open(os.path.join(site, "davinci_runtime.pth"), "w") as handle:
        handle.write("import _davinci_runtime\n")
    return paths


def _options(args):
    """The plan options from the parsed command line and a config file.

    Parameters
    ----------
    args : argparse.Namespace
        ``main``'s arguments.

    Returns
    -------
    dict
        ``decide``'s options, with ``answered`` (the keys a flag or the
        config set) and ``config`` (the file read, or "").

    Raises
    ------
    ConfigError
        The config file cannot be used.
    """
    config, path = {}, args.config or ""
    if path:
        config = read_config(path)
    runtimes = {}
    if config.get("opencl"):
        runtimes["opencl"] = config["opencl"]
    if args.runtimes:
        runtimes["*"] = args.runtimes
    for item in args.runtime or []:
        name, _, choice = item.partition("=")
        runtimes[name.strip()] = choice.strip()
    answered = set(config)
    for key in ("route", "sources", "prefix", "python", "march", "link_bin",
                "tune"):
        if getattr(args, key, None):
            answered.add(key)
    if runtimes:
        answered.add("opencl")
    mode = args.mode or ("root" if os.geteuid() == 0 else "user")
    route = args.route or config.get("route")
    if route in ROUTE_LETTERS:
        route = ROUTE_LETTERS[route]
    prefix = args.prefix or config.get("prefix") or ""
    link = "" if args.no_link else (args.link_bin or config.get("link_bin"))
    return {"mode": mode, "prefix": prefix, "env": args.env,
            "no_link": args.no_link,
            "engine_gpu": config.get("engine_gpu"),
            "engine_tmp": config.get("engine_tmp"),
            "route": route, "sources": args.sources or config.get("sources"),
            "python": args.python or config.get("python"),
            "march": args.march or config.get("march") or "native",
            "tune": bool(args.tune) or config.get("tune") == "on",
            "link_bin": link, "runtimes": runtimes,
            "wheelhouse": args.wheelhouse or "", "source": args.source or "",
            "answered": sorted(answered), "config": path,
            "dry_run": args.dry_run}


def _parser():
    """The command line.

    Returns
    -------
    argparse.ArgumentParser
        ``report`` / ``plan`` / ``profile`` / ``preload`` and their options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("report", "plan", "profile",
                                           "preload", "changes"))
    parser.add_argument("--root", default="/", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("user", "root"))
    parser.add_argument("--route", choices=ROUTES + tuple(ROUTE_LETTERS))
    parser.add_argument("--sources", choices=pkgs.SOURCES)
    parser.add_argument("--config")
    parser.add_argument("--save-config", dest="save_config")
    parser.add_argument("--prefix")
    parser.add_argument("--env", choices=("auto", "conda", "venv"),
                        default="auto")
    parser.add_argument("--python", choices=hwdetect.PYTHONS)
    parser.add_argument("--march")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--runtimes", choices=("local", "system", "skip"))
    parser.add_argument("--runtime", action="append", metavar="NAME=CHOICE")
    parser.add_argument("--wheelhouse")
    parser.add_argument("--source")
    parser.add_argument("--link-bin", dest="link_bin")
    parser.add_argument("--no-link", dest="no_link", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true")
    parser.add_argument("--probe", action="store_true",
                        help="report: measure the storage throughput")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", help="plan: write the shell variables here")
    parser.add_argument("--work", help="plan: the scratch folder")
    parser.add_argument("--plan-json", dest="plan_json")
    parser.add_argument("--engine-json", dest="engine_json")
    parser.add_argument("--site", help="preload: the site-packages folder")
    parser.add_argument("--env-default", dest="env_default", action="append",
                        metavar="NAME=VALUE",
                        help="preload: an engine default the user accepted")
    parser.add_argument("--before", help="changes: the snapshot before")
    parser.add_argument("--after", help="changes: the snapshot after")
    return parser


def _offer_save(args, plan, facts, ask=input, say=print):
    """After a dry run in a terminal: offer to save the answers.

    Parameters
    ----------
    args : argparse.Namespace
        The arguments.
    plan : dict
        The plan.
    facts : dict
        The facts.
    ask, say : callable
        Input and output.
    """
    say("\nSave these answers for later runs (./install.sh --yes --config "
        "FILE)?")
    try:
        reply = ask("file [Enter: %s, n: no]: " % DEFAULT_CONFIG).strip()
    except EOFError:
        return
    if reply.lower() in ("n", "no"):
        return
    path = os.path.expanduser(reply or DEFAULT_CONFIG)
    write_config(path, answers_of(plan), plan["devices"])
    say("saved: %s" % path)


def main(argv=None):
    """``report``, ``plan``, ``profile`` or ``preload``.

    Parameters
    ----------
    argv : list of str or None
        The arguments (``sys.argv[1:]`` when None).

    Returns
    -------
    int
        0, or 2 when the plan has a problem or a config is unusable.
    """
    args = _parser().parse_args(argv)
    if args.action == "preload":
        for path in write_preload(args.prefix, args.site,
                                  args.env_default or ()):
            print("preload   " + path)
        for item in args.env_default or ():
            print("default   " + item)
        return 0
    if args.action == "changes":
        with open(args.plan_json) as handle:
            saved = json.load(handle)
        print("\n".join(change_report(read_snapshot(args.before),
                                      read_snapshot(args.after),
                                      saved["plan"])))
        return 0
    if args.action == "profile":
        with open(args.plan_json) as handle:
            saved = json.load(handle)
        engine = None
        if args.engine_json and os.path.exists(args.engine_json):
            with open(args.engine_json) as handle:
                try:
                    engine = json.load(handle)
                except ValueError:
                    engine = None
        write_profile(args.out, saved["facts"], saved["plan"], engine)
        return 0
    try:
        options = _options(args)
    except (ConfigError, OSError) as error:
        print("install.sh: the config cannot be used: %s" % error,
              file=sys.stderr)
        return 2
    system = hwdetect.System(args.root)
    facts = hwdetect.detect(system, options["prefix"] or None)
    if args.probe:
        roles = {}
        for role, info in facts["storage"].items():
            here = info["path"]
            while here != "/" and not os.path.isdir(here):
                here = os.path.dirname(here)
            if os.access(here, os.W_OK):
                roles[role] = here
        facts["storage_probe"] = hwdetect.probe_storage(roles)
    if args.action == "report":
        print(render_report(facts, options, system, args.work))
        if args.probe:
            for role, result in sorted(facts["storage_probe"].items()):
                print("probe     %-6s %s" % (role, result))
        return 0
    asked = args.interactive and sys.stdin.isatty()
    if asked:
        print("\n".join(["== davinci install: this machine"]
                        + _machine_lines(facts)
                        + ["== compute devices (what this release uses)"]
                        + _device_lines(facts)))
        options = ask_questions(facts, options, system, workdir=args.work)
    plan = decide(facts, options, system, args.work)
    if args.json:
        json.dump({"facts": facts, "plan": plan}, sys.stdout, indent=1)
        print()
    else:
        print(render(facts, plan, machine=not asked))
    answers = os.path.join(args.work, "answers.conf") if args.work else ""
    if answers:
        write_config(answers, answers_of(plan), plan["devices"])
    if args.plan_json:
        with open(args.plan_json, "w") as handle:
            json.dump({"facts": facts, "plan": plan}, handle)
    if args.save_config:
        write_config(args.save_config, answers_of(plan), plan["devices"])
        print("saved     the answers: %s" % args.save_config)
    elif args.dry_run and args.interactive and sys.stdin.isatty():
        _offer_save(args, plan, facts)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(shell_lines(plan, answers))
    return 2 if args.action == "plan" and plan["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
