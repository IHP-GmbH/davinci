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


def build(out_dir, coverage=False, jobs=None):
    """Compile the tool into ``out_dir``.

    Parameters
    ----------
    out_dir : str
        Where the binary goes. Created if absent.
    coverage : bool, optional
        Add gcov instrumentation, and `-O0` with it -- at `-O2` the
        inliner attributes a line to whichever function it was folded
        into and the report stops meaning what it says.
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

    Notes
    -----
    REBUILT ONLY WHEN A SOURCE IS NEWER than the binary or an object,
    headers included, OR THE FLAGS CHANGED (``flags.txt`` beside the
    binary records them: a generic build never reuses a native object).
    Under the standing ``rm -rf build`` before an install that is every
    time; a by-hand build into a kept directory pays for one edit with one
    compile.
    """
    compiler = available()
    if compiler is None:
        return None

    # The same target CPU and the same arithmetic as the extensions
    # (setup.py): no fused multiply-add, whatever the CPU offers.
    flags = ["-std=c++20", "-fopenmp", "-ffp-contract=off", *march_flags(),
             f"-I{os.path.join(ENGINE, 'src', 'core')}"]
    if coverage:
        flags += ["-O0", "-g", "--coverage", "-fprofile-update=atomic"]
    else:
        flags += ["-O2"]

    os.makedirs(out_dir, exist_ok=True)
    binary = os.path.join(out_dir, BINARY)
    stamp = os.path.join(out_dir, "flags.txt")
    try:
        with open(stamp, encoding="utf-8") as handle:
            same_flags = handle.read() == " ".join([compiler, *flags])
    except OSError:
        same_flags = False
    if same_flags and os.path.exists(binary) \
            and os.path.getmtime(binary) >= _newest_source():
        return binary

    # Compile to objects in parallel, then link. One command per source
    # so a rebuild after one edit is one compile -- and so the .gcno
    # files land somewhere gcovr can be pointed at.
    obj_dir = os.path.join(out_dir, "obj")
    os.makedirs(obj_dir, exist_ok=True)
    objects, running = [], []
    limit = jobs or default_jobs()
    for rel in SOURCES:
        obj = os.path.join(obj_dir, rel.replace("/", "_")[:-4] + ".o")
        objects.append(obj)
        src = os.path.join(ENGINE, rel)
        if same_flags and os.path.exists(obj) \
                and os.path.getmtime(obj) >= _newest_source():
            continue
        while len(running) >= limit:                    # loop-ok: process pool
            running.pop(0).wait()
        running.append(subprocess.Popen(
            [compiler, *flags, "-c", src, "-o", obj],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    for proc in running:                                # loop-ok: process pool
        out = proc.communicate()[0]
        if proc.returncode != 0:
            raise RuntimeError(f"compiling the tool failed:\n{out}")

    link = subprocess.run(
        [compiler, *flags, *objects, "-o", binary, "-lz", "-lpthread"],
        capture_output=True, text=True, check=False)
    if link.returncode != 0:
        raise RuntimeError(f"linking the tool failed:\n{link.stderr}")
    with open(stamp, "w", encoding="utf-8") as handle:
        handle.write(" ".join([compiler, *flags]))
    return binary
