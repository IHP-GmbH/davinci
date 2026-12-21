# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""Build the davinci extensions and the one program the repository ships.

TWO EXTENSIONS. ``davinci._core`` is the IO and hierarchy core: the
GDS / OASIS readers, the layout database, the placement tree, the report
dump and the OASIS writer, from src/core/ (``SOURCES``).
``davinci._kernel`` is the geometry core's C++ geometry -- the booleans
(over the vendored Clipper2 in src/third_party/), the sizer, the edge and
distance kernels, the relations, the nets, and the hierarchical drivers
the deep route runs in C++ (the merge audit, the halo map, the resolve,
the lift of a deep ``&`` / ``-``) -- from src/kernel/ (``KERNEL_SOURCES``). Why
they are two and not one is said where the second is declared.

SOURCES ARE LISTED EXPLICITLY, not globbed. src/ also holds the tool's own
translation units (src/tools/, src/core/io/gds_writer.cpp, src/core/io/lyrdb_probe.cpp),
which the extension does not link; a glob would pull them in. Add a file
here when the extension starts to need it.

DAVINCI_COVERAGE=1 BUILDS FOR COVERAGE (CI no longer runs it; the build
is kept for a local coverage measurement), and instruments BOTH halves of
the core extension in one pass, because they need different instruments
and a build that carried only one would leave the other looking untested:

  the C++ core   -fprofile-arcs -ftest-coverage, read afterwards by
                 gcov. -O0 with it, deliberately -- at -O3 the inliner
                 attributes a line to whichever function it was folded
                 into, and the report stops meaning what it says.
  _core.pyx      Cython's `linetrace` directive plus CYTHON_TRACE_NOGIL,
                 which is what lets coverage.py's Cython plugin map the
                 generated C++ back to the .pyx lines. Without the
                 macro the directive compiles to nothing at all and the
                 report is silently empty.

The build is SLOW and the extension it produces is slower still -- that
is the price of a trace call per line -- so this is never the build you
install: build it in place, run the suite against it, and put the tree
back.

THIS BUILD ALSO PRODUCES THE ONE PROGRAM the repository ships,
`davinci-lyrdb2layout`, and installs it into the environment's bin/ so
that `pip install .` is all it takes to have it on PATH. It is a SECOND
compile, not part of either extension: src/tools/ is not in SOURCES below
and no extension links it. Its own source list lives in
_toolbuild.py beside this file. testing/tools/ runs the installed binary
and builds nothing, so the program that is installed IS the program that
is tested. DAVINCI_COVERAGE=1 instruments it too, for the same reason it
instruments both halves of the extension.

EVERY COMPILE RUNS ON ALL CPUS BUT ONE by default, IN ONE POOL: the
translation units of both extensions and of the tool go into one queue,
the largest source first (the longest compile starts first, so the last
ones to finish are short), and the links follow once the queue is done.
DAVINCI_BUILD_JOBS=N sets the count instead (for a machine whose memory,
not its CPUs, is the limit). `_toolbuild.default_jobs()` is the one place
the number is decided. setuptools' own `--parallel` option could not do
this: it fans out across EXTENSIONS, one thread per Extension object, so
with two extensions it would compile at most two sources at once, each
extension's sources still one after another. See
`build_ext.build_extensions` below for how the one pool is run instead.

CYTHON RUNS ON EVERY .pyx AT ONCE, one process per module (cythonize's
`nthreads`, in fork processes: the default start method of python 3.14,
forkserver, would import the running main script again in each worker),
and writes the generated C++ under build/cython/, so the standing
`rm -rf build` clears it with everything else.

NO DEBUG INFORMATION: -g0 comes after python's own -g, so a build is -O3
-g0 with the target's -march (below) and ships no .debug_* section.

THE BUILD TARGETS THIS MACHINE'S CPU by default: DAVINCI_MARCH=native
(the default) compiles every translation unit -- both extensions and the
tool -- with -march=native; DAVINCI_MARCH=generic with -march=x86-64
-mtune=generic, the baseline every x86-64 CPU runs; any other value is
passed on as -march=<value> (for example x86-64-v3). The flag comes after
any CFLAGS / CXXFLAGS (a conda compiler's -march=nocona among them), so it
is the one that decides. A wheel that leaves this machine must be built
generic: a native build runs only on a CPU with the same instructions.

THE ANSWERS DO NOT DEPEND ON THE TARGET: every translation unit compiles
with -ffp-contract=off, so no a*b+c is fused into one multiply-add on a
CPU that has the instruction. The x86-64 baseline has none, so a generic
build computes exactly what it computed before, and a native build
computes the same.

A TUNED BUILD, DAVINCI_TUNE=1 (install.sh --tune; off by default), reads
the machine and adds to the flags above (`_toolbuild.tune_profile`): the
CPU -march=native stands for, named (-march=NAME -mtune=NAME: on a hybrid
CPU "native" also carries the core the compiler happens to run on);
-fno-semantic-interposition -fno-plt -fno-math-errno on every unit and
-Wl,-O1 -Wl,-Bsymbolic-functions on every link; and, with GCC, link-time
optimisation, its jobs per link DAVINCI_LTO_JOBS -- which install.sh --tune
sets from this machine's measured LTO memory (installer/ltomem.py) -- or
every CPU the build may use (0 switches LTO off). -ffp-contract=off and the
distance kernels' -fwrapv stay. A tuned build must answer exactly as the
default one; it becomes the default only once measured faster.

Metadata -- name, version, dependencies, packages -- is NOT here. It is
in pyproject.toml's [project] table, which is authoritative; repeating
any of it here creates a second copy to drift. This file declares only
what a declarative table cannot express: the extension, the tool, and
how they are built.
"""
import functools
import logging
import multiprocessing
import os
import re
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext as _build_ext
from Cython.Build import cythonize

COVERAGE = os.environ.get("DAVINCI_COVERAGE") == "1"

ROOT = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(ROOT)

# Imported by path position, not by package: this module sits beside
# setup.py precisely so that an install never reaches into testing/.
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import _toolbuild                                        # noqa: E402
import _cudabuild                                        # noqa: E402

# Under build/ so that the standing `rm -rf build davinci/_core.cpp`
# clears the tool as well -- one gesture, no stale binary surviving it.
TOOL_DIR = os.path.join(ROOT, "build", "tools")
TOOL_PATH = os.path.join(TOOL_DIR, _toolbuild.BINARY)

SOURCES = [
    "davinci/_core.pyx",
    # common
    "../src/core/common/types.cpp",
    "../src/core/common/log.cpp",
    "../src/core/common/settings.cpp",
    # io
    "../src/core/io/stream_reader.cpp",
    "../src/core/io/gzip_utils.cpp",
    "../src/core/io/lyrdb_dump.cpp",
    "../src/core/io/oasis_writer.cpp",
    "../src/core/io/parsers/gds_parser.cpp",
    "../src/core/io/parsers/oasis_index.cpp",
    "../src/core/io/parsers/oasis_substrate.cpp",
    # hierarchy
    "../src/core/hierarchy/layout_database.cpp",
    "../src/core/hierarchy/study_columns.cpp",
    "../src/core/hierarchy/layout_database_probe.cpp",
    "../src/core/io/layout_probe.cpp",
    "../src/core/io/route_select.cpp",
    "../src/core/io/oasis_probe.cpp",
    "../src/core/hierarchy/oasis_hierarchy_reader.cpp",
    "../src/core/hierarchy/cell_layer_decoder.cpp",
    "../src/core/geometry/oasis_polygon_processor.cpp",
    "../src/core/hierarchy/registries.cpp",
    "../src/core/hierarchy/layer_reader.cpp",
    "../src/core/hierarchy/lift_walk.cpp",
    "../src/core/hierarchy/placement_tree.cpp",
    "../src/core/hierarchy/klayout_extent.cpp",
    "../src/core/hierarchy/deep_scalar.cpp",
    "../src/core/hierarchy/row_frames.cpp",
]

# -ffp-contract=off, EVERY translation unit: a transformed coordinate is
# `a*x + b*y` with each product and the sum formed as separate float64
# operations, the rounding the flattened coordinates are defined by
# (src/core/hierarchy/placement_tree.cpp), and the same holds for every
# floating-point step of the geometry kernel and Clipper2. A fused
# multiply-add would round differently on a tie; a native build on a CPU
# with FMA would then answer differently from a generic one.
COMPILE_ARGS = ["-std=c++20", "-fopenmp", "-ffp-contract=off"]
LINK_ARGS = ["-fopenmp", "-Wl,--build-id"]
# Keep the C++ reference fingerprint tied to the package's single version source.
MACROS = [("DAVINCI_ENGINE_VERSION", '"' + runpy.run_path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "davinci", "_version.py"))["__version__"] + '"')]
DIRECTIVES = {"language_level": 3}

# THE TUNED BUILD (DAVINCI_TUNE=1, see the top of this file): None unless asked for.
TUNE = None if COVERAGE else _toolbuild.tune_profile()
COMPILE_ARGS += TUNE.march if TUNE else _toolbuild.march_flags()

if COVERAGE:
    # -fprofile-update=atomic because the reader is OpenMP: the default
    # counter update is a non-atomic read-modify-write, and two threads
    # in the same parsed cell lose increments. The lost counts do not
    # change WHICH lines ran, but they make a hot line look cold.
    COMPILE_ARGS += ["-O0", "-g", "--coverage", "-fprofile-update=atomic"]
    LINK_ARGS += ["--coverage"]
    # CYTHON_TRACE_NOGIL turns line tracing on. CYTHON_USE_SYS_MONITORING=0
    # decides WHICH tracing, and without it the measurement is empty on
    # this interpreter: from python 3.13 Cython emits its trace calls
    # through PEP 669 sys.monitoring, and coverage.py cannot host a
    # plugin file tracer -- which is exactly what the Cython plugin is
    # -- on its sysmon core. The two halves each pick the modern path
    # and never meet. Cython guards the choice with #ifndef, so forcing
    # 0 emits the legacy sys.settrace path that coverage's ctrace core
    # does see. Coverage build only; it changes nothing about a normal
    # one.
    MACROS += [("CYTHON_TRACE_NOGIL", "1"),
               ("CYTHON_USE_SYS_MONITORING", "0")]
    DIRECTIVES.update(linetrace=True, binding=True)
else:
    # -g0 after python's default -g: optimised, without debug information.
    COMPILE_ARGS += ["-O3", "-g0"]

if TUNE:
    # After -O3: the tuned flags, and the link flags (an LTO link is given
    # the compile flags too, so it optimises the program as the units were).
    COMPILE_ARGS += TUNE.compile
    LINK_ARGS += _toolbuild.tune_link_args(TUNE, COMPILE_ARGS)

# Cython's output goes under build/, cleared by the standing `rm -rf build`.
CYTHON_BUILD_DIR = os.path.join("build", "cython")

extension = Extension(
    name="davinci._core",
    sources=SOURCES,
    include_dirs=[os.path.join(ENGINE, "src", "core")],
    libraries=["z"],
    define_macros=MACROS,
    extra_compile_args=COMPILE_ARGS,
    extra_link_args=LINK_ARGS,
    language="c++",
)

# THE GEOMETRY CORE'S GEOMETRY, a SECOND extension (davinci._kernel) over
# the tree under src/kernel/. Second, not merged into _core, because the two
# trees each define davinci::common, davinci::io and davinci::geometry --
# a `common/types.hpp` in each, a different `Layout` in each -- and one
# include path cannot hold both. HIDDEN VISIBILITY keeps every one of
# those symbols inside this shared object; only the module's init leaves
# it, so the two never meet even when both are loaded. Both link the same
# system libgomp, so the process still has the one OpenMP runtime _core
# already brought.
KERNEL = os.path.join(ENGINE, "src", "kernel")
THIRD_PARTY = os.path.join(ENGINE, "src", "third_party")
KERNEL_SOURCES = ["davinci/_kernel.pyx"] + [
    os.path.join("..", "src", "kernel", f) for f in (
        "bridge/rings.cpp",
        "bridge/keyhole.cpp",
        "bridge/exact.cpp",
        "bridge/exact_walks.cpp",
        "bridge/exact_tasks.cpp",
        "bridge/exact_split.cpp",
        "bridge/exact_crossings.cpp",
        "bridge/manhattan_union.cpp",
        "bridge/exact_reach_spans.cpp",
        "bridge/exact_merge_spans32.cpp",
        "bridge/exact_merge_spans64.cpp",
        "bridge/piece_sort.cpp",
        "bridge/edge_clip.cpp",
        "bridge/edge_clip_cutters.cpp",
        "bridge/edge_clip_walk.cpp",
        "bridge/edge_clip_rows.cpp",
        "bridge/sizer.cpp",
        "bridge/distance.cpp",
        "bridge/edge_lines.cpp",
        "bridge/edge_boolean.cpp",
        "bridge/edge_meet.cpp",
        "bridge/edge_length.cpp",
        "bridge/window_area.cpp",
        "bridge/pair_polygons.cpp",
        "bridge/ring_tidy.cpp",
        "bridge/edge_extend.cpp",
        "bridge/corner_marks.cpp",
        "checks/distance_checks.cpp",
        "checks/distance_checks_rows.cpp",
        "checks/distance_checks_positive.cpp",
        "checks/distance_checks_empty.cpp",
        "checks/pipeline.cpp",
        "checks/pair_rules.cpp",
        # the device lane of the self-pool checks (GPU libraries loaded at run time)
        "checks/lane/driver.cpp",
        "checks/lane/choice.cpp",
        "checks/lane/kernel_source.cpp",
        "checks/lane/net_kernel_source.cpp",
        # the machine-capability probe and the resource budget (every device API
        # opened at run time, never linked)
        "machine/probe_detail.cpp",
        "machine/host_probe.cpp",
        "machine/accelerator_probe.cpp",
        "machine/calibration.cpp",
        "machine/profile.cpp",
        "machine/resources.cpp",
        # the one math interface: its CPU, OpenCL and optional-library backends, the router,
        # the forms (the libraries are opened at run time; none is a build dependency)
        "machine/math_cpu.cpp",
        "machine/math_opencl.cpp",
        "machine/math_graphblas.cpp",
        "machine/math_blas.cpp",
        "machine/column_ops.cpp",
        "machine/math_router.cpp",
        "machine/forms.cpp",
        "machine/npu.cpp",
        # the hierarchical two-layer index and driver (davinci._cpphier, davinci._cppgpu)
        "hier/index.cpp",
        "hier/two_layer.cpp",
        "hier/two_layer_build.cpp",
        "hier/two_layer_solve.cpp",
        "hier/two_layer_run.cpp",
        # the merge audit of one hierarchical layer (davinci._cpphier)
        "hier/merge_audit.cpp",
        # the halo map of one hierarchical layer (the deep resolve's pairs)
        "hier/halo_map.cpp",
        # the deep resolve (groups, lift, materialise) on those pairs
        "hier/resolve.cpp",
        # the deep and / not answered in the cells (the lift)
        "hier/lift_clip.cpp",
        # the hierarchical read merge of one layer (davinci._cpphmerge)
        "hier/hier_merge.cpp",
        "hier/hier_merge_search.cpp",
        "hier/hier_merge_resolve.cpp",
        "hier/hier_merge_views.cpp",
        # the deep merge under bending placements: clusters level by level (davinci._cppcmds)
        "hier/bent_merge.cpp",
        # how an audited layer's placed images lie against a flat region
        "hier/image_relation.cpp",
        "api/layout_cache.cpp",
        "api/polygon_set.cpp",
        "api/polygon_set_edges.cpp",
        "api/polygon_set_filters.cpp",
        "api/polygon_set_join.cpp",
        "api/polygon_set_booleans.cpp",
        "api/polygon/component_grouping.cpp",
        "api/polygon/grid.cpp",
        "api/edge_set.cpp",
        "operations/corner_operation.cpp",
        "operations/edge_boolean_operation.cpp",
        "operations/edge_intersections_operation.cpp",
        "operations/edge_extended_operation.cpp",
        "operations/edge_polygon_set_clip_operation.cpp",
        "operations/edge_segment_operation.cpp",
        "operations/middle_operation.cpp",
        "operations/move_operation.cpp",
        "operations/rotate_operation.cpp",
        "operations/scale_operation.cpp",
        "common/types.cpp",
        "io/gzip_utils.cpp",
        "io/memory_cache.cpp",
        "io/stream_reader.cpp",
        "geometry/polygon_merger.cpp",
        "geometry/polygon_merger_holes.cpp",
        "geometry/polygon_merger_stitch.cpp",
        "geometry/polygon_merger_union.cpp",
        "geometry/merge_snap.cpp",
        "geometry/packed_rings.cpp",
        "geometry/polygon_healer.cpp",
        "geometry/polygon_healer_paths.cpp",
        "geometry/polygon_healer_heal.cpp",
        "geometry/polygon_stitcher.cpp",
        "geometry/topology.cpp",
        "geometry/edge_pair_marker.cpp",
        "geometry/boolean_engine.cpp",
        "geometry/boolean_engine_groups.cpp",
        "geometry/density_analyzer.cpp",
        "filtering/polygon_relation.cpp",
        "filtering/edge_relation.cpp",
        "filtering/edge_polygon_relation.cpp",
        "filtering/hole_filter.cpp",
        "filtering/perimeter_filter.cpp",
        "connectivity/net_components.cpp",
        "connectivity/component_totals.cpp")] + [
    # NOT clipper.offset.cpp: nothing compiled here offsets a polygon.
    os.path.join("..", "src", "third_party", "clipper2", "src", f) for f in (
        "clipper.engine.cpp",
        "clipper.rectclip.cpp")]
# THE 1.3.0 PORT (Python execution moved to C++): each port area keeps its
# sources under src/kernel/port/<area>/ and its binding in
# davinci/_port_<area>.pxi, so parallel work never edits one list. Only
# that folder is globbed (sorted, so the build order is stable).
KERNEL_SOURCES += sorted(
    os.path.relpath(os.path.join(root, f), os.path.dirname(os.path.abspath(__file__)))
    for root, _dirs, files in os.walk(os.path.join(KERNEL, "port"))
    for f in files if f.endswith(".cpp"))

# The target CPU is COMPILE_ARGS' -march (DAVINCI_MARCH, see the top of this
# file): native by default, generic for a wheel that leaves this machine.
# -funroll-loops is the one of the geometry core's own flags kept.
KERNEL_COMPILE_ARGS = list(COMPILE_ARGS) + [
    "-fvisibility=hidden", "-fvisibility-inlines-hidden"]
if not COVERAGE:
    KERNEL_COMPILE_ARGS.append("-funroll-loops")

# THE DISTANCE KERNELS' ARITHMETIC IS PART OF THEIR ANSWER (src/kernel/checks/
# distance_checks.hpp, "BUILD REQUIREMENT"): signed int64 overflow wraps, and no
# multiply-add is fused -- a contracted a*b+c moves a marker endpoint by a dbu.
# -fwrapv is added to those sources only, by the compile hook below, so nothing
# else in the kernel tree changes how it is optimised; -ffp-contract=off is in
# COMPILE_ARGS already (every source) and is repeated here so the requirement
# stays visible where it is stated.
CHECKS_SOURCE_MARK = "/src/kernel/checks/"
CHECKS_EXTRA_FLAGS = ["-fwrapv", "-ffp-contract=off"]


def _postargs_for(source, extra_postargs):
    """The compiler's trailing arguments for one translation unit.

    Parameters
    ----------
    source : str
        The translation unit's path.
    extra_postargs : list of str or None
        The extension's own trailing arguments.

    Returns
    -------
    list of str or None
        ``extra_postargs``, plus :data:`CHECKS_EXTRA_FLAGS` for a distance
        kernel source.
    """
    if CHECKS_SOURCE_MARK in source.replace(os.sep, "/"):
        return list(extra_postargs or []) + CHECKS_EXTRA_FLAGS
    return extra_postargs


kernel_extension = Extension(
    name="davinci._kernel",
    sources=KERNEL_SOURCES,
    include_dirs=[KERNEL,
                  os.path.join(THIRD_PARTY, "clipper2", "include")],
    # dl: the device lane opens the GPU libraries at run time (never linked)
    libraries=["z", "dl"],
    define_macros=MACROS,
    extra_compile_args=KERNEL_COMPILE_ARGS,
    extra_link_args=LINK_ARGS,
    language="c++",
)

# THE KERNEL'S PARTS. davinci._kernel is compiled from _kernel.pyx and every
# davinci/_kernel_<part>.pyx beside it: each is its own Cython module, so
# each is one generated C++ unit and they compile side by side, where the
# one module was a 37 MiB unit that held a single core for minutes. They
# are all linked into _kernel's ONE shared object, so the C++ kernel and its
# state exist once. A part is cythonized under its own name (its own
# PyInit__kernel_<part>); davinci/_kernelparts.py imports it from that
# file, and davinci._kernel re-exports every name.
KERNEL_PARTS = [
    Extension(f"davinci.{name[:-4]}", [f"davinci/{name}"], include_dirs=kernel_extension.include_dirs,
              language="c++")
    for name in sorted(os.listdir(os.path.join(ROOT, "davinci")))
    if name.startswith("_kernel_") and name.endswith(".pyx")]


def _with_parts(modules):
    """The two extensions to build, the kernel's parts linked into the kernel.

    Parameters
    ----------
    modules : list of Extension
        `_cythonize`'s answer for the core, the kernel and every part.

    Returns
    -------
    list of Extension
        ``davinci._core`` and ``davinci._kernel``, the latter with every
        part's generated C++ among its sources.
    """
    by_name = {module.name: module for module in modules}
    kernel = by_name["davinci._kernel"]
    for part in KERNEL_PARTS:                       # loop-ok: one per part
        kernel.sources += by_name[part.name].sources
    return [by_name["davinci._core"], kernel]


class build_ext(_build_ext):
    """Build the extensions, and the tool beside them.

    THE TOOL IS HOOKED HERE, not onto build_scripts, for two reasons.
    `setuptools.command.build_scripts` does not exist -- setuptools never
    overrode that command, so subclassing it means importing either the
    vendored `setuptools._distutils` (private, and it has moved before)
    or `distutils` (gone from the stdlib in 3.12, present only while
    setuptools injects it). Neither is a stable thing to build an
    install on. `setuptools.command.build_ext` is public and stable.

    And the ORDER is already what is needed: bdist_wheel runs `build`
    (whose sub-commands end with build_ext) before install_data collects
    `data_files`. Compiling here means the binary exists by the time it
    is asked for.

    THE BINARY IS NOT DECLARED AS A `script`, which is the obvious thing
    to reach for and does not work: distutils' build_scripts calls
    `tokenize.open()` on every entry to look for a shebang, which reads
    the file as TEXT and raises on an ELF header -- measured, it fails
    the whole wheel build. `data_files` with a "bin" destination lands in
    the wheel's .data/data/bin/, which the installer unpacks relative to
    sys.prefix: the same place, without the text path.
    """

    def build_extensions(self):
        """Compile every unit of both extensions and the tool in one pool, then link.

        Notes
        -----
        Three steps:

        1. Each extension goes through setuptools' own `build_extension`
           with the compiler's `compile` and `link_shared_object` REPLACED
           FOR THE DURATION OF THIS CALL: `compile` records one job per
           object still to build and returns the object list, the link is
           recorded and deferred. The jobs are written in terms of the
           same three internals distutils' own `compile` is --
           `_setup_compile` (which objects to build, and their directories
           made), `_get_cc_args` (the preprocessor and `-c` arguments) and
           `_compile` (one source to one object) -- so nothing about WHAT
           is compiled changes, only how many at once. The tool's units
           (`_toolbuild.plan`) join the same list.
        2. One thread pool of `_toolbuild.default_jobs()` workers runs
           them all, the largest source first.
        3. The links run, side by side, once every compile is done.

        UNIX COMPILERS ONLY. MSVC overrides `compile()` wholesale and
        has no per-object step to fan out; the `-std=c++20 -fopenmp`
        flags above are gcc's in any case, so that path is not a build
        this project has.
        """
        compiler = self.compiler
        self.announce("davinci: " + _toolbuild.describe(TUNE), logging.INFO)
        if compiler.compiler_type != "unix":
            super().build_extensions()
            self._tool = _toolbuild.build(TOOL_DIR, coverage=COVERAGE)
            return
        self.check_extensions_list(self.extensions)
        units, links = [], []
        serial = (compiler.compile, compiler.link_shared_object)
        compiler.compile = functools.partial(_record_compiles, compiler, units)
        compiler.link_shared_object = functools.partial(_record_link, serial[1], links)
        try:
            for ext in self.extensions:             # loop-ok: one per extension
                self.build_extension(ext)
        finally:
            compiler.compile, compiler.link_shared_object = serial
        tool = _toolbuild.plan(TOOL_DIR, coverage=COVERAGE)
        if tool is not None:
            units += [(os.path.getsize(src), functools.partial(_toolbuild.compile_unit, argv))
                      for src, argv in tool.units]
            links.append(functools.partial(_toolbuild.finish, tool))
        units += self._cuda_units()
        _run_pool(self, units, "compiling {n} translation units, {w} at a time")
        results = _run_pool(self, [(0, link) for link in links], "linking {n} products")
        self._tool = results[-1] if tool is not None else None

    def _cuda_units(self):
        """The CUDA routes' programs as compile jobs of the pool (python/_cudabuild.py).

        Returns
        -------
        list of tuple
            ``(cost, job)`` per program: each writes its fatbin beside the
            kernel extension, the costliest first in the pool (nvcc is the
            slowest compile). None when the builder's probe finds no CUDA
            compiler or no card; the log says which.
        """
        cuda = _cudabuild.plan()
        package = os.path.dirname(self.get_ext_fullpath("davinci._kernel"))
        decision = (f"built for {cuda.arch_text} by {cuda.nvcc} ({cuda.version})" if cuda.programs
                    else f"not built: {cuda.reason}")
        # route 3 (unified memory): the same programs, where a card and the driver can run it
        unified_built, unified = _cudabuild.unified_verdict(
            cuda, _cudabuild.unified_facts() if cuda.programs else {},
            os.environ.get("DAVINCI_CUDA_UVM", "").strip())
        _cudabuild.record(package, decision, unified)
        self.announce(f"davinci: the CUDA routes are {decision}",
                      logging.INFO if cuda.programs else logging.WARNING)
        self.announce(f"davinci: {unified}", logging.INFO if unified_built else logging.WARNING)
        if not cuda.programs:
            return []
        scratch = os.path.join(self.build_temp, "cuda")
        return [(1 << 40, functools.partial(_cudabuild.compile_program, cuda, program, package, scratch))
                for program in cuda.programs]

    def run(self):
        """Build the extensions and the tool into build/tools/.

        A build tree kept from a build with other flags (another
        DAVINCI_MARCH, or DAVINCI_TUNE) is rebuilt whole: setuptools reuses
        an object by its timestamp alone, so a generic build would otherwise
        link the native objects left from the build before it.
        """
        stamp = os.path.join(self.build_temp, "davinci-flags.txt")
        flags = " ".join(KERNEL_COMPILE_ARGS + CHECKS_EXTRA_FLAGS + LINK_ARGS)
        try:
            with open(stamp, encoding="utf-8") as handle:
                if handle.read() != flags:
                    self.force = True
        except OSError:
            self.force = True
        self._tool = None
        super().run()
        os.makedirs(self.build_temp, exist_ok=True)
        with open(stamp, "w", encoding="utf-8") as handle:
            handle.write(flags)
        if self._tool is None:
            # No C++ compiler -- which cannot happen if the extension
            # above just compiled, so this is the path where setup() was
            # reached some other way. Say so; silence would look like
            # success, and the tool would simply be missing from bin/.
            self.announce(
                "davinci: no C++ compiler found; skipping "
                f"{_toolbuild.BINARY}. The package installs without it.",
                logging.WARNING)


def _record_compiles(compiler, units, sources, output_dir=None, macros=None,
                     include_dirs=None, debug=0, extra_preargs=None,
                     extra_postargs=None, depends=None):
    """distutils' `compile`, recording one job per object instead of compiling.

    Parameters
    ----------
    compiler : CCompiler
        The unix compiler the jobs run on.
    units : list
        Receives ``(cost, job)`` per object still to build: the source's
        size in bytes, and a callable that compiles it.
    sources : list of str
        The translation units.
    output_dir, macros, include_dirs, debug, extra_preargs, \
    extra_postargs, depends
        Exactly as `CCompiler.compile` takes them.

    Returns
    -------
    list of str
        Every object file, built or not, in source order.
    """
    macros, objects, extra_postargs, pp_opts, build = compiler._setup_compile(
        output_dir, macros, include_dirs, sources, depends, extra_postargs)
    cc_args = compiler._get_cc_args(pp_opts, debug, extra_preargs)
    units += [(_unit_cost(build[obj][0]),
               functools.partial(compiler._compile, obj, build[obj][0], build[obj][1], cc_args,
                                 _postargs_for(build[obj][0], extra_postargs), pp_opts))
              for obj in objects if obj in build]
    return objects


def _record_link(link, links, *args, **kwargs):
    """distutils' `link_shared_object`, deferred until every compile is done.

    Parameters
    ----------
    link : callable
        The compiler's own `link_shared_object`.
    links : list
        Receives the deferred call.
    *args, **kwargs
        Exactly as `CCompiler.link_shared_object` takes them.
    """
    links.append(functools.partial(link, *args, **kwargs))


def _unit_cost(source):
    """A translation unit's expected compile cost, for the largest-first order.

    Parameters
    ----------
    source : str
        The translation unit's path.

    Returns
    -------
    int
        The source's size in bytes, plus the size of each private
        ``<name>_detail.hpp`` beside it that it includes. A source split
        into parts keeps what the parts share -- types, templates, small
        helpers -- in that header, so a part of a few lines of its own can
        instantiate most of the header's templates; counting the header
        starts such a part among the first instead of the last.
    """
    cost = os.path.getsize(source)
    folder = os.path.dirname(source)
    with open(source, encoding="utf-8", errors="replace") as handle:
        head = handle.read(4096)
    for name in re.findall(r'#include "(?:[\w/]+/)?(\w+_detail\.hpp)"', head):  # loop-ok: a few includes
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            cost += os.path.getsize(path)
    return cost


def _run_pool(command, jobs, what):
    """Run jobs on `_toolbuild.default_jobs()` threads, the costliest first.

    Parameters
    ----------
    command : Command
        The build command, for its log.
    jobs : list of tuple
        ``(cost, callable)``; each callable runs one compile or link.
    what : str
        The log line, with ``{n}`` jobs and ``{w}`` workers.

    Returns
    -------
    list
        Each job's result, in the order given.

    Raises
    ------
    BaseException
        The first failure, after the jobs not yet started are cancelled:
        the remaining cpus are not spent on work nobody will link.
    """
    if not jobs:
        return []
    workers = min(_toolbuild.default_jobs(), len(jobs))
    command.announce("davinci: " + what.format(n=len(jobs), w=workers), logging.INFO)
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i][0])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {i: pool.submit(jobs[i][1]) for i in order}
        try:
            return [futures[i].result() for i in range(len(jobs))]
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def _cythonize(modules):
    """Cython over every module at once, into build/cython/.

    Parameters
    ----------
    modules : list of Extension
        The extensions, with their ``.pyx`` sources.

    Returns
    -------
    list of Extension
        The same extensions, their ``.pyx`` replaced by the generated C++.

    Notes
    -----
    One process per ``.pyx`` (at most `_toolbuild.default_jobs()`), FORKED:
    python 3.14's default start method on Linux is forkserver, whose server
    imports the running main script again -- a ``python setup.py ...`` run
    would then run setup() inside it. A fork copies the parent instead. At
    this point the build has started no thread, so the fork is safe.
    """
    count = sum(src.endswith(".pyx") for ext in modules for src in ext.sources)
    previous = multiprocessing.get_start_method(allow_none=True)
    multiprocessing.set_start_method("fork", force=True)
    try:
        return cythonize(modules, compiler_directives=DIRECTIVES, build_dir=CYTHON_BUILD_DIR,
                         nthreads=min(_toolbuild.default_jobs(), count))
    finally:
        multiprocessing.set_start_method(previous, force=True)


setup(
    ext_modules=_with_parts(_cythonize([extension, kernel_extension] + KERNEL_PARTS)),
    data_files=([("bin", [TOOL_PATH])] if _toolbuild.available() else []) + [
        ("share/davinci/licenses", ["../LICENSE", "../NOTICE"]),
        ("share/davinci/licenses/clipper2", ["../src/third_party/clipper2/LICENSE"]),
    ],
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
