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
"""Build ``davinci-lyrdb2layout``, the one program in this repository.

WHY THIS FILE HOLDS THE SOURCE LIST
-----------------------------------
The tool is not built by anything else. ``setup.py`` builds the two
*extensions* (``davinci._core`` and ``davinci._kernel``) from their own
lists and compiles ``src/tools/`` into neither; there is no CMakeLists.
So this list is the record,
and it lives HERE -- beside ``setup.py``, inside the directory a build
always has -- rather than under ``testing/``, so that installing the
package never depends on the test tree being present.

``setup.py`` imports this module and installs the binary alongside the
extensions, which is what puts it on ``PATH`` in a venv. The tool tests in
``testing/tools/`` run THAT installed binary and build nothing, so the
program that is installed is the program that is tested. ONE record,
executed by every install; a recipe that rots fails the install.

An earlier record -- a hand-written shell recipe kept outside the build --
went stale without anyone noticing: it still named ``lyrdb_to_gds_main.cpp``
after the file had been renamed to ``lyrdb_to_layout_main.cpp`` and the tool
had grown an OASIS writer. A list that a build and a test both execute cannot
rot that way.

WHAT THIS MEANS FOR COVERAGE (the local coverage build, not run in CI)
-----------------------------------------------------------------------
``gds_writer.cpp``, ``lyrdb_probe.cpp`` and the tool's own lines are in NO
other build, so without this they would be invisible to the coverage
instrument -- not uncovered, unmeasured. ``reconstruct_cell_instances``
is compiled into the core extension too but only the tool calls it, so
the tool's run is what measures it.
"""
import os
import platform
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)

# Every translation unit the tool needs, relative to the engine root.
# lyrdb_dump.cpp is deliberately absent: that is the report WRITER the
# python extension uses, and the tool only ever reads a report.
SOURCES = (
    "src/tools/lyrdb_to_layout_main.cpp",
    "src/kernel/port/p5/run_context.cpp",
    "src/core/io/gds_writer.cpp",
    "src/core/io/oasis_writer.cpp",
    "src/core/io/lyrdb_probe.cpp",
    "src/core/io/layout_probe.cpp",
    "src/core/io/oasis_probe.cpp",
    "src/core/io/stream_reader.cpp",
    "src/core/io/gzip_utils.cpp",
    "src/core/io/parsers/gds_parser.cpp",
    "src/core/io/parsers/oasis_index.cpp",
    "src/core/io/parsers/oasis_substrate.cpp",
    "src/core/hierarchy/cell_layer_decoder.cpp",
    "src/core/hierarchy/layer_reader.cpp",
    "src/core/hierarchy/layout_database.cpp",
    "src/core/hierarchy/layout_database_probe.cpp",
    "src/core/hierarchy/oasis_hierarchy_reader.cpp",
    # the probe's layer totals check that a placement tree matches its store
    "src/core/hierarchy/placement_tree.cpp",
    "src/core/hierarchy/deep_scalar.cpp",
    "src/core/hierarchy/registries.cpp",
    "src/core/geometry/oasis_polygon_processor.cpp",
    "src/core/common/log.cpp",
    "src/core/common/settings.cpp",
    "src/core/common/types.cpp",
)

BINARY = "davinci-lyrdb2layout"

#: ``DAVINCI_MARCH`` values with a meaning of their own; anything else that
#: looks like an architecture name is passed on as ``-march=<value>``.
MARCH_DEFAULT = "native"


def march_flags(value=None):
    """The compiler flags that choose the CPU a build targets.

    Parameters
    ----------
    value : str or None
        ``native`` (this machine's CPU), ``generic`` (the baseline every
        CPU of the architecture runs) or a ``-march`` name such as
        ``x86-64-v3``. None reads ``DAVINCI_MARCH`` (default ``native``).

    Returns
    -------
    list of str
        The flags, for the extensions and the tool alike. A generic build
        on an architecture other than x86-64 adds none (the compiler's
        default is its baseline).

    Raises
    ------
    ValueError
        The value is not an architecture name (letters, digits, ``-``,
        ``_``, ``.`` and ``+``).
    """
    if value is None:
        value = os.environ.get("DAVINCI_MARCH", "").strip() or MARCH_DEFAULT
    if value == "generic":
        if platform.machine() in ("x86_64", "AMD64"):
            return ["-march=x86-64", "-mtune=generic"]
        return []
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", value):
        raise ValueError(
            f"DAVINCI_MARCH must be native, generic or a -march name, not {value!r}")
    return [f"-march={value}"]


# THE TUNED BUILD (DAVINCI_TUNE=1; install.sh --tune). Off by default: the
# default build is the one every gate measured. On, the build reads this
# machine -- its compiler, the CPU -march=native stands for, the memory and
# CPUs it may use -- and adds what follows to the default flags; nothing
# that changes an answer: -ffp-contract=off stays on every unit, -fwrapv on
# the distance kernels, and no -ffast-math / -Ofast / -funsafe-math-*.
#
#   -march=NAME -mtune=NAME  the CPU -march=native resolves to, named: on a
#                            hybrid CPU "native" also carries the core the
#                            compiler happens to run on (its L1 size), so
#                            two compiles of one unit could differ
#   -fno-semantic-interposition, -fno-plt, -Wl,-O1, -Wl,-Bsymbolic-functions
#                            calls inside one extension bind directly to
#                            its own functions
#   -fno-math-errno          sqrt and the other libm calls need not set
#                            errno: the engine reads errno only after
#                            strtod and system calls, never after libm
#   -flto / -flto=N          link-time optimisation across every unit of
#                            an extension (GCC only), N LTO jobs per link:
#                            DAVINCI_LTO_JOBS, which install.sh --tune sets
#                            from this machine's MEASURED LTO memory
#                            (installer/ltomem.py); unset, every CPU this
#                            process may use. 0 switches LTO off. No size
#                            or limit is assumed here.

#: ``DAVINCI_TUNE`` values that switch the tuned build on, and off.
TUNE_ON = ("1", "on", "yes", "true")
TUNE_OFF = ("", "0", "off", "no", "false")

#: Added to every translation unit of a tuned build.
TUNED_COMPILE = ("-fno-semantic-interposition", "-fno-plt", "-fno-math-errno")
#: Added to every link of a tuned build.
TUNED_LINK = ("-Wl,-O1", "-Wl,-Bsymbolic-functions")


class TuneProfile(NamedTuple):
    """What a tuned build adds, decided for this machine.

    Attributes
    ----------
    march : list of str
        The target-CPU flags, in place of :func:`march_flags`.
    compile : list of str
        Added to every translation unit after the default flags.
    link : list of str
        Added to every link (:func:`tune_link_args` adds the compile
        flags an LTO link needs).
    lto_jobs : int
        LTO jobs per link; 0 when LTO is off.
    notes : list of str
        What was detected and why, one line each, for the build log.
    """

    march: list
    compile: list
    link: list
    lto_jobs: int
    notes: list


def resolve_native(compiler):
    """The CPU ``-march=native`` stands for on this machine, by name.

    Parameters
    ----------
    compiler : str
        The C++ compiler.

    Returns
    -------
    tuple of (str, str) or None
        ``(march, mtune)`` as the compiler reports them for ``native``
        (GCC's ``-Q --help=target``), or None when it does not say (clang
        prints no such report).
    """
    try:
        done = subprocess.run([compiler, "-march=native", "-Q", "--help=target"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, check=False, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    found = {}
    for line in done.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in ("-march=", "-mtune="):
            found[parts[0]] = parts[1]
    march = found.get("-march=")
    if not march or march == "native" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", march):
        return None
    mtune = found.get("-mtune=") or march
    if mtune == "native" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", mtune):
        mtune = march
    return march, mtune


def compiler_family(compiler):
    """Whether the C++ compiler is GCC, clang or something else.

    Parameters
    ----------
    compiler : str
        The C++ compiler.

    Returns
    -------
    str
        ``"gcc"``, ``"clang"`` or ``"other"`` (also when it cannot be run).
    """
    try:
        done = subprocess.run([compiler, "--version"], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True, check=False, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return "other"
    text = done.stdout.lower()
    first = text.splitlines()[0] if text else ""
    if "clang" in first:
        return "clang"
    if "free software foundation" in text or "gcc" in first or "g++" in first:
        return "gcc"
    return "other"


def lto_jobs(cpus, family):
    """How many LTO jobs each link of a tuned build runs.

    Parameters
    ----------
    cpus : int
        :func:`usable_cpus`.
    family : str
        :func:`compiler_family`.

    Returns
    -------
    tuple of (int, str)
        The jobs per link (0: no LTO) and why, for the build log.

    Raises
    ------
    ValueError
        ``DAVINCI_LTO_JOBS`` is set to anything but a non-negative integer.

    Notes
    -----
    ``DAVINCI_LTO_JOBS=N`` decides when set (0 switches LTO off): install.sh
    --tune sets it from this machine's MEASURED LTO memory (installer/
    ltomem.py: an earlier tuned build's whole-program step and one job's
    peak, against the memory available now). Unset -- a build without the
    installer, or the machine's first tuned build -- every usable CPU, and
    LTO with GCC only. No memory size or job limit is assumed here.
    """
    asked = os.environ.get("DAVINCI_LTO_JOBS", "").strip()
    if asked:
        if not asked.isdigit():
            raise ValueError(f"DAVINCI_LTO_JOBS must be a non-negative integer, not {asked!r}")
        jobs = int(asked)
        return jobs, (f"LTO with {jobs} jobs per link (DAVINCI_LTO_JOBS)" if jobs
                      else "no LTO (DAVINCI_LTO_JOBS=0)")
    if family != "gcc":
        return 0, f"no LTO: the compiler is {family}, LTO is set up for GCC only"
    jobs = max(1, cpus)
    return jobs, f"LTO with {jobs} jobs per link: every usable CPU (DAVINCI_LTO_JOBS unset)"


def tune_profile(value=None, compiler=None, cpus=None):
    """The tuned build for this machine, or None when it is not asked for.

    Parameters
    ----------
    value : str or None
        ``1`` / ``on`` / ``yes`` / ``true`` or ``0`` / ``off`` / ``no`` /
        ``false`` / empty; None reads ``DAVINCI_TUNE`` (default off).
    compiler : str or None
        The C++ compiler; None: :func:`available`.
    cpus : int or None
        None: :func:`usable_cpus`.

    Returns
    -------
    TuneProfile or None
        None when the tuned build is off.

    Raises
    ------
    ValueError
        ``DAVINCI_TUNE`` (or ``DAVINCI_MARCH``, ``DAVINCI_LTO_JOBS``) holds
        a value it does not take.
    """
    if value is None:
        value = os.environ.get("DAVINCI_TUNE", "")
    setting = value.strip().lower()
    if setting in TUNE_OFF:
        return None
    if setting not in TUNE_ON:
        raise ValueError(f"DAVINCI_TUNE must be 1 / on or 0 / off, not {value!r}")
    compiler = compiler or available()
    notes = []
    target = os.environ.get("DAVINCI_MARCH", "").strip() or MARCH_DEFAULT
    named = resolve_native(compiler) if target == "native" and compiler else None
    if named:
        march = [f"-march={named[0]}", f"-mtune={named[1]}"]
        notes.append(f"-march=native is {named[0]} here (tune {named[1]}): named, so every "
                     "unit compiles for the same CPU whichever core runs the compiler")
    else:
        march = march_flags(target)
        if target == "native":
            notes.append("the compiler does not name its native CPU: -march=native kept")
    family = compiler_family(compiler) if compiler else "other"
    if cpus is None:
        cpus = usable_cpus()
    jobs, why = lto_jobs(cpus, family)
    notes.append(why)
    compile_flags, link_flags = list(TUNED_COMPILE), list(TUNED_LINK)
    if jobs:
        compile_flags.append("-flto")
        link_flags += [f"-flto={jobs}", "-fuse-linker-plugin"]
    return TuneProfile(march, compile_flags, link_flags, jobs, notes)


def tune_link_args(profile, compile_args):
    """The link flags a tuned build adds.

    Parameters
    ----------
    profile : TuneProfile or None
        :func:`tune_profile`.
    compile_args : list of str
        The flags every unit was compiled with.

    Returns
    -------
    list of str
        ``profile.link``; with LTO, also the compile flags (but includes,
        defines, ``-std`` and ``-flto`` itself), because an LTO link
        compiles the program again and must optimise it as the units were
        (``-O3``, the ``-march``, ``-ffp-contract=off``, ...). Empty for no
        profile.
    """
    if profile is None:
        return []
    args = list(profile.link)
    if profile.lto_jobs:
        args += [a for a in compile_args
                 if not a.startswith(("-I", "-D", "-std=")) and a != "-flto" and a not in args]
    return args


def describe(profile):
    """One line for the build log: the default build, or what tuning added.

    Parameters
    ----------
    profile : TuneProfile or None
        :func:`tune_profile`.

    Returns
    -------
    str
    """
    if profile is None:
        return "default build flags (DAVINCI_TUNE=1 / install.sh --tune for the tuned build)"
    return "tuned build: " + " ".join(profile.march + profile.compile + profile.link) + \
        " -- " + "; ".join(profile.notes)


def available():
    """Whether a C++ compiler exists to build the tool with.

    Returns
    -------
    str or None
        The compiler, or None. ``setup.py`` uses this to decide whether
        to declare the script at all: declaring one that cannot be built
        turns a missing compiler into a failed install of the whole
        package, and the extensions do not need the tool to be useful.
    """
    return os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")


def usable_cpus():
    """How many cpus this process may run on.

    Returns
    -------
    int
        At least 1.

    Notes
    -----
    The process's own affinity mask, not the box's cpu count, so a
    container or a ``taskset`` is honoured: ``os.process_cpu_count`` on
    3.13+, ``os.sched_getaffinity`` on Linux before that. Only where
    neither exists is it ``os.cpu_count``. Before this fallback existed a
    3.12 build on a 48-cpu machine started 47 compilers under a 6-cpu
    ``taskset`` and was killed for memory.
    """
    if hasattr(os, "process_cpu_count"):
        count = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):
        count = len(os.sched_getaffinity(0))
    else:
        count = os.cpu_count()
    return max(1, count or 1)


def default_jobs():
    """How many compiles run at once: every usable cpu but one.

    Returns
    -------
    int
        At least 1.

    Raises
    ------
    ValueError
        ``DAVINCI_BUILD_JOBS`` is set to anything but a positive integer.

    Notes
    -----
    The same number for the extensions and for the tool: this is the one
    place the count is decided. The cpu left over keeps the machine
    answering while the build runs. ``DAVINCI_BUILD_JOBS=N`` replaces it,
    for a machine whose memory, not its cpus, is the limit: each compiler
    holds up to about 1 GB, so many cpus and little memory kill the build.
    """
    asked = os.environ.get("DAVINCI_BUILD_JOBS", "").strip()
    if asked:
        if not asked.isdigit() or int(asked) < 1:
            raise ValueError(
                f"DAVINCI_BUILD_JOBS must be a positive integer, not {asked!r}")
        return int(asked)
    return max(1, usable_cpus() - 1)


def _newest_source():
    """The mtime of the most recently edited source or header.

    Returns
    -------
    float
        Seconds since the epoch.

    Notes
    -----
    Headers are walked too. setuptools does not track them and that has
    cost this project a day before now -- a fix that appeared to do
    nothing because the object files were reused.
    """
    newest = 0.0
    # The placement tree shares its transform arithmetic with the geometry kernel.
    for rel in (*SOURCES, "src/kernel/port/p5/transforms.hpp",
                "src/kernel/port/p5/run_context.hpp"):
        newest = max(newest, os.path.getmtime(os.path.join(ENGINE, rel)))
    for root, _, names in os.walk(os.path.join(ENGINE, "src", "core")):
        for name in names:
            if name.endswith((".hpp", ".h")):
                newest = max(newest, os.path.getmtime(os.path.join(root, name)))
    return newest


class ToolPlan(NamedTuple):
    """What building the tool still takes.

    Attributes
    ----------
    binary : str
        Where the program goes.
    units : list of tuple
        ``(source, argv)`` per translation unit still to compile; each
        ``argv`` compiles one source to one object.
    link : list of str or None
        The link command, or None when the binary is current.
    stamp : tuple of str
        ``(path, text)``: the flags record written after the link.
    """

    binary: str
    units: list
    link: list
    stamp: tuple


def plan(out_dir, coverage=False):
    """The compiles and the link that build the tool into ``out_dir``.

    Parameters
    ----------
    out_dir : str
        Where the binary goes. Created if absent.
    coverage : bool, optional
        Add gcov instrumentation, and `-O0` with it -- at `-O3` the
        inliner attributes a line to whichever function it was folded
        into and the report stops meaning what it says.

    Returns
    -------
    ToolPlan or None
        None if no C++ compiler is available. A plan with no units and no
        link when the binary is current.

    Notes
    -----
    REBUILT ONLY WHEN A SOURCE IS NEWER than the binary or an object,
    headers included, OR THE FLAGS CHANGED (``flags.txt`` beside the
    binary records them: a generic build never reuses a native object).
    Under the standing ``rm -rf build`` before an install that is every
    time; a by-hand build into a kept directory pays for one edit with one
    compile. ``setup.py`` runs the units in the one compile pool it shares
    with both extensions; :func:`build` runs them on its own.
    """
    compiler = available()
    if compiler is None:
        return None

    # The same target CPU and the same arithmetic as the extensions
    # (setup.py): no fused multiply-add, whatever the CPU offers. -O3 -g0,
    # the flags of every build: optimised, and no debug information. A
    # tuned build (DAVINCI_TUNE) adds the same flags as the extensions'.
    tune = None if coverage else tune_profile()
    flags = ["-std=c++20", "-fopenmp", "-ffp-contract=off",
             *(tune.march if tune else march_flags()),
             f"-I{os.path.join(ENGINE, 'src', 'core')}"]
    if coverage:
        flags += ["-O0", "-g", "--coverage", "-fprofile-update=atomic"]
    else:
        flags += ["-O3", "-g0"]
    if tune:
        flags += tune.compile

    os.makedirs(out_dir, exist_ok=True)
    binary = os.path.join(out_dir, BINARY)
    stamp = os.path.join(out_dir, "flags.txt")
    try:
        with open(stamp, encoding="utf-8") as handle:
            same_flags = handle.read() == " ".join([compiler, *flags])
    except OSError:
        same_flags = False
    record = (stamp, " ".join([compiler, *flags]))
    newest = _newest_source()
    if same_flags and os.path.exists(binary) and os.path.getmtime(binary) >= newest:
        return ToolPlan(binary, [], None, record)

    # One command per source, so a rebuild after one edit is one compile --
    # and so the .gcno files land somewhere gcovr can be pointed at.
    obj_dir = os.path.join(out_dir, "obj")
    os.makedirs(obj_dir, exist_ok=True)
    objects, units = [], []
    for rel in SOURCES:
        obj = os.path.join(obj_dir, rel.replace("/", "_")[:-4] + ".o")
        objects.append(obj)
        src = os.path.join(ENGINE, rel)
        if same_flags and os.path.exists(obj) and os.path.getmtime(obj) >= newest:
            continue
        units.append((src, [compiler, *flags, "-c", src, "-o", obj]))
    # The link repeats every compile flag already, so an LTO link optimises as the units were.
    link = [compiler, *flags, *(tune.link if tune else []), *objects, "-o", binary, "-lz", "-lpthread"]
    return ToolPlan(binary, units, link, record)


def compile_unit(argv):
    """Compile one of the tool's translation units.

    Parameters
    ----------
    argv : list of str
        The command, from :func:`plan`.

    Raises
    ------
    RuntimeError
        If the compiler fails; the message carries its output.
    """
    done = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"compiling the tool failed:\n{done.stdout}")


def finish(tool):
    """Link the tool once every unit of its plan is compiled.

    Parameters
    ----------
    tool : ToolPlan
        The plan whose units have all been compiled.

    Returns
    -------
    str
        Path to the binary.

    Raises
    ------
    RuntimeError
        If the link fails.
    """
    if tool.link is None:
        return tool.binary
    link = subprocess.run(tool.link, capture_output=True, text=True, check=False)
    if link.returncode != 0:
        raise RuntimeError(f"linking the tool failed:\n{link.stderr}")
    with open(tool.stamp[0], "w", encoding="utf-8") as handle:
        handle.write(tool.stamp[1])
    return tool.binary


def build(out_dir, coverage=False, jobs=None):
    """Compile the tool into ``out_dir`` on its own.

    Parameters
    ----------
    out_dir : str
        Where the binary goes. Created if absent.
    coverage : bool, optional
        Add gcov instrumentation (see :func:`plan`).
    jobs : int, optional
        Parallel compiles. Defaults to `default_jobs()`: every cpu but
        one.

    Returns
    -------
    str or None
        Path to the binary, or None if no C++ compiler is available.

    Raises
    ------
    RuntimeError
        If the compiler runs and fails.
    """
    tool = plan(out_dir, coverage=coverage)
    if tool is None:
        return None
    if tool.units:
        with ThreadPoolExecutor(max_workers=jobs or default_jobs()) as pool:
            list(pool.map(compile_unit, [argv for _src, argv in tool.units]))
    return finish(tool)
