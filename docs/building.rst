.. _building-building-davinci-from-source:

Building Davinci from source
============================

Davinci is C++20 under two Cython extensions -- ``davinci._core``, the IO and
hierarchy core (``src/core/``), and ``davinci._kernel``, the
geometry core (``src/kernel/``, over a vendored Clipper2) -- plus one program,
``davinci-lyrdb2layout``. ``import davinci`` needs the compiled modules: there
is no pure-Python fallback and no published wheel yet, so building from source
is the normal way to get the engine. This page is the complete recipe -- the
toolchain, the one-command build and its options, the by-hand equivalent, an
install of the package alone, the GPU and coverage variants, the tests, and the one
ritual every rebuild must start with.

If you only want a working environment, run ``./build.sh`` and go to
:ref:`building-7-running-the-tests`; :doc:`getting_started/install` is the
short form of the same story. The rest of this page is for when a build
misbehaves or you are changing the engine itself.

.. contents:: On this page
   :local:
   :depth: 1

.. _building-1-what-you-need:

1. What you need
----------------

.. list-table::
   :header-rows: 1

   * -
     - Minimum
     - Notes
   * - Python
     - 3.10
     - Development happens on 3.14
   * - C++ compiler
     - GCC 11+ / Clang 14+
     - C++20 with OpenMP; ``<concepts>``, ``<span>``, designated initialisers
   * - zlib headers
     - any
     - Compressed layouts are read through zlib (Debian/Ubuntu: ``zlib1g-dev``)
   * - ``numpy``
     - 1.24
     - **Required at runtime** -- a layer's columns are handed out as NumPy
       arrays when you read them
   * - ``Cython``
     - 3.0
     - Build-time only
   * - ``setuptools``
     - 77
     - Build-time only (the SPDX ``license`` string in ``pyproject.toml``)
   * - OpenCL loader
     - optional, at run time
     - Only for a GPU run: the C++ kernels reach the GPU through OpenCL
       (``libOpenCL.so.1``)

``python/pyproject.toml`` declares ``numpy`` as the only runtime
dependency. Geometry kernels run in C++. Some Python adapters read or convert
whole NumPy columns between commands, for example to check coordinate bounds
when converting edge pairs to polygons. The interaction map
(:meth:`~davinci.Layer.find_polygon_interactions` and the group calls beside
it) has native C++ paths, including the group merge; those paths return host
columns. How a command reaches the C++ kernels is described in
:doc:`internals/cpp_route`.

Check your toolchain before you start:

.. code-block:: bash

   c++ --version                     # must support -std=c++20
   python -c "import sys; print(sys.version)"

``build.sh`` runs the same check itself, as a tiny C++20 program using
``<concepts>``, ``<span>``, OpenMP and zlib, and names the missing piece if it
does not compile.

.. _building-2-the-build:

2. The build
------------

.. _building-one-command:

One command
^^^^^^^^^^^

.. code-block:: bash

   git clone https://github.com/IHP-GmbH/davinci.git
   cd davinci
   ./build.sh

That is the whole build. ``build.sh`` works in six steps, stops at the first
failure and names it, and echoes every command it runs so a failure can be
reproduced by hand from the log:

1. **toolchain** -- a C++20 compiler with OpenMP, zlib headers, Python 3.10+;
2. **venv** -- ``./.venv`` is created if absent, reused if present, and removed
   only by ``--fresh``;
3. **packages** -- ``requirements-test.txt``, then ``pip check`` so the
   dependency graph is satisfied rather than quiet. This is a development
   environment; for the package alone see :ref:`building-package-alone`;
4. **clean** -- ``python/build``, ``python/davinci/_core.cpp`` and
   ``python/davinci/_kernel.cpp`` go, always
   (see :ref:`building-3-always-clean-first`);
5. **build** -- ``pip install python/ --no-build-isolation`` compiles both
   extensions and ``davinci-lyrdb2layout`` -- every translation unit, on all
   CPUs but one -- and installs them;
6. **verify** -- from a neutral directory, so the import cannot be satisfied by
   the source tree: ``davinci`` imports from the venv and the tool is in its
   ``bin/``.

.. list-table::
   :header-rows: 1

   * - option
     - effect
   * - ``--venv DIR``
     - build into ``DIR`` instead of ``./.venv``; an existing venv is reused
   * - ``--python EXE``
     - the interpreter the venv is made from (default ``python3``; 3.10 or newer)
   * - ``--coverage``
     - a local coverage build (not run in CI); it uses the same venv unless
       ``--venv`` is given -- see :ref:`building-6-a-coverage-build`
   * - ``--fresh``
     - delete the venv first; the only way the script ever removes one
   * - ``--skip-deps``
     - leave the venv's packages alone; rebuild and reinstall davinci only
   * - ``--test``
     - run the CPU correctness tests in parallel (``pytest testing -n auto``)
   * - ``-h``, ``--help``
     - print the options above and exit

Then activate the environment, or call its binaries by path:

.. code-block:: bash

   source .venv/bin/activate
   python -c "import davinci; print(davinci.__version__)"
   command -v davinci-lyrdb2layout
   davinci-lyrdb2layout --help

The converter's ``--help`` prints usage to stdout and exits with status 0. To exercise
the converter, see :ref:`building-8-the-command-line-tool`.

Rebuilding after a change is the same command again -- ``./build.sh
--skip-deps`` when only davinci changed. The script always starts from a clean
build tree and leaves one behind, so the stale-object trap of
:ref:`building-3-always-clean-first` cannot bite.

.. _building-by-hand:

By hand
^^^^^^^

Everything the script does, as the commands it runs:

.. code-block:: bash

   python3 -m venv .venv && source .venv/bin/activate

   # Runtime + build + test + lint, in one file. The build tools are in
   # here rather than left to pyproject because --no-build-isolation means
   # pip will NOT supply them; see below.
   pip install -r requirements-test.txt

   cd python
   rm -rf build davinci/_core.cpp davinci/_kernel.cpp    # ALWAYS. See section 3.
   pip install . --no-build-isolation

.. warning::

   ``rm -rf build davinci/_core.cpp davinci/_kernel.cpp`` **before every
   build**, without exception (since 1.4.0 the generated C++ is under
   ``build/cython/``; the two file names clear a tree an earlier version
   built). setuptools does not track headers and Cython regenerates its C++
   on timestamp rather than on content, so a stale tree is reused silently and an edit appears to do
   nothing. :ref:`building-3-always-clean-first` has the three ways this has
   bitten.

That also compiles ``davinci-lyrdb2layout`` and puts it in the environment's
``bin/``, so it is on ``PATH`` with the venv active. It is a separate compile,
from its own source list in ``python/_toolbuild.py``; see :doc:`tools`.

.. _building-package-alone:

Installing the package alone
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To install the package alone, without the development tools, let pip supply
the build tools itself (no ``--no-build-isolation``). In a virtual environment
(a system Python on Debian or Ubuntu refuses ``pip install`` outright), from
``python/``:

.. code-block:: bash

   python3 -m venv ~/davinci-venv && source ~/davinci-venv/bin/activate
   pip install .              # the engine, with numpy

.. _building-every-cpu-but-one:

Every CPU but one
^^^^^^^^^^^^^^^^^

Every compile -- each extension's translation units and the tool's -- runs in
parallel on **all CPUs but one**. ``default_jobs()`` in
``python/_toolbuild.py`` is the one place the number is decided: the process's
own CPU count minus one, never below 1, read from the process's affinity mask
(``os.process_cpu_count`` on Python 3.13+, ``os.sched_getaffinity`` on Linux
before that) so a container or a ``taskset`` builds on the CPUs it was actually
given. The one left over keeps the machine answering while the build runs.

**Many CPUs and little memory:** per-compiler memory is not
measured. If a compiler is killed for memory (``Killed signal terminated program
cc1plus``, or a build stops without a compiler error), reduce concurrent
compilation with ``DAVINCI_BUILD_JOBS``:

.. code-block:: bash

   DAVINCI_BUILD_JOBS=4 pip install .          # or: DAVINCI_BUILD_JOBS=4 ./build.sh

setuptools' own ``--parallel`` option could not do this: it fans out across
*extensions*, one thread per ``Extension``, so with two extensions it would
compile at most two sources at once, each extension's sources still one after
another. ``build_ext.build_extensions`` in ``setup.py`` instead records every
translation unit of both extensions and of the tool, runs them in **one**
thread pool (the largest source first), and links once every compile is done.
The jobs are written in terms of the same three distutils internals the serial
``compile`` uses, so nothing about *what* is compiled changes. Cython runs on
every ``.pyx`` at once (one forked process per module) and writes the
generated C++ under ``python/build/cython/``. Since 1.4.0 ``davinci._kernel``
is compiled from ``_kernel.pyx`` and every ``_kernel_<part>.pyx`` beside it:
each part is its own Cython module and generated C++ unit, and all are linked
into ``_kernel``'s one shared object (``davinci/_kernelparts.py`` imports them;
``davinci._kernel`` re-exports every name).

.. _building-target-cpu:

For this CPU, or for any CPU
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A build from source is compiled **for the CPU it runs on**
(``-march=native``): both extensions and the tool. Such a build runs only on a
CPU with the same instructions, so build **generic** for anything that leaves
the machine -- a wheel, a container image, a shared install:

.. code-block:: bash

   DAVINCI_MARCH=generic pip install .        # -march=x86-64 -mtune=generic
   DAVINCI_MARCH=x86-64-v3 pip install .      # or any -march name

``DAVINCI_MARCH`` is ``native`` when unset. The flag comes after any
``CFLAGS`` / ``CXXFLAGS``, so it decides. The reports do not depend on it:
every source compiles with ``-ffp-contract=off``, so no multiply-add is fused
on a CPU that has the instruction. A build tree left by a build with other
flags is rebuilt whole.

The tuned build
^^^^^^^^^^^^^^^

``DAVINCI_TUNE=1`` (``./install.sh --tune``) asks for a **tuned** build. It is
off by default -- the default build is the one the published results measured -- and
becomes the default only once measured faster with the same answers. It reads
the machine and adds:

- **this CPU, by name**: ``-march=NAME -mtune=NAME`` in place of
  ``-march=native``, from the compiler's own report for ``native`` (GCC). On a
  hybrid CPU "native" also carries the core the compiler happens to run on, so
  two compiles of one unit could differ.
- **direct calls inside an extension**: ``-fno-semantic-interposition
  -fno-plt``; links ``-Wl,-O1 -Wl,-Bsymbolic-functions``.
- **libm without errno**: ``-fno-math-errno`` (the engine reads ``errno`` only
  after ``strtod`` and system calls).
- **link-time optimisation** (GCC only): ``-flto``; links ``-flto=N
  -fuse-linker-plugin``, N per link MEASURED on this machine: ``install.sh
  --tune`` reads its record of an earlier tuned build's LTO memory
  (``installer/ltomem.py``, ``~/.cache/davinci/machine/lto-memory.json``) -- the
  whole-program steps' peak and one job's peak -- and runs as many jobs as the
  memory available now carries, at most every usable CPU. The machine's first
  tuned build runs every usable CPU and is measured; without the installer,
  every usable CPU. No size or limit is assumed.
  ``DAVINCI_LTO_JOBS=N`` decides, ``0`` switches LTO off.

.. code-block:: bash

   DAVINCI_TUNE=1 pip install . --no-build-isolation      # tuned, for this machine
   DAVINCI_TUNE=1 DAVINCI_LTO_JOBS=0 pip install . ...     # tuned without LTO

What stays: ``-O3 -g0``, ``-ffp-contract=off`` on every unit, ``-fwrapv`` on
the distance kernels; never ``-ffast-math`` or ``-Ofast``.
``DAVINCI_MARCH=generic`` (or a name) is kept as given. The build log names what
was detected (``davinci: tuned build: ...``), and the installer prints the LTO
measurement (``lto  measured ...``).

The three requirement files
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - file
     - holds
   * - ``python/pyproject.toml``
     - the package's authoritative metadata: name, version, ``numpy`` as the
       only runtime dependency, and the build-system table
   * - ``requirements.txt``
     - what the development environment runs with, as a lower bound: numpy
   * - ``requirements-test.txt``
     - the above, plus Cython/setuptools/wheel to build, pytest and its plugins,
       the ``klayout`` wheel (the reference implementation the fixtures are
       written with, pinned), ``gdstk``, flake8, coverage, and the
       documentation tools

``numpy`` is the only Python runtime dependency. Hierarchy depth, the
on-demand CSR cell graph and connected-component labelling are implemented
in C++.

``--no-build-isolation`` means pip will **not** supply the build tools, so
``requirements-test.txt`` has to -- that is why Cython, setuptools and wheel
are listed there rather than left to ``pyproject.toml``'s build-system table.

.. note::

   Neither extension compiles against the NumPy C API: no Cython module
   (``_core.pyx``, ``_kernel.pyx`` and its ``_kernel_<part>.pyx`` parts)
   ``cimport``\ s numpy; they only ``import`` it at the Python level, and ``include_dirs`` names the engine's headers (and
   Clipper2's) alone. So the extensions have no direct NumPy C-ABI version
   dependency; diagnose an import failure from its traceback and the installed
   package versions (:ref:`building-9-troubleshooting`).

Verify
^^^^^^

.. code-block:: bash

   cd ..                             # anywhere but python/
   python -c "import davinci; print(davinci.__version__)"

It prints the release this site documents, |release|, and the package's
location. The version the module reports is the one the installer recorded:

.. doctest::

   >>> import davinci
   >>> from importlib.metadata import version
   >>> davinci.__version__ == version("davinci")
   True

.. warning::

   Run the check from **outside** ``python/``. Importing from inside the source
   directory picks up the source tree rather than the installed package, which
   hides a broken install until much later -- the symptom is
   ``ModuleNotFoundError: davinci._core``.

.. _building-3-always-clean-first:

3. Always clean first
---------------------

.. warning::

   **``rm -rf build davinci/_core.cpp davinci/_kernel.cpp`` before every
   build.** This is not superstition, and each of the three reasons has cost
   real debugging time:

   - **setuptools does not track headers.** Change a ``.hpp`` and it sees
     nothing to do, so the old object files are reused and your fix appears to
     have no effect.
   - **Cython regenerates its C++ (under ``build/cython/``) on timestamp,
     not on content or directives.** A ``.pyx`` edit that does not move the
     clock forward is silently ignored.
   - **Two environments can share ``python/build/``.** A tree left by a
     different interpreter or a different flag set is reused without complaint
     -- a coverage build reusing an ``-O3`` tree measures nothing.

   The clean step costs a rebuild. ``build.sh`` does it for you, before and
   after every build, for both generated extension sources.

.. _building-4-editable-development-installs:

4. Editable / development installs
----------------------------------

``./build.sh --skip-deps`` skips the dependency installation but still cleans
and rebuilds the extensions and the tool. A direct ``pip install .
--no-build-isolation`` from ``python/`` may reuse current build artifacts,
which is quicker for a pure ``.py`` edit; clean first after any C++ or Cython
change:

.. code-block:: bash

   ./build.sh --skip-deps                       # clean rebuild, packages untouched
   cd python && pip install . --no-build-isolation   # by hand; may reuse build/

.. warning::

   **Never copy files into ``site-packages`` by hand.** A manual ``cp`` can
   leave a mixed package -- new Python beside a stale extension -- and every
   test result after that is a lie. Reinstall instead; it is quick.

A C++ or ``.pyx`` change requires the full clean ritual from
:ref:`building-2-the-build`.

.. _building-5-a-gpu-enabled-build:

5. GPU support
--------------

Building the package needs no GPU compiler or device. On an eligible GPU run,
the OpenCL runtime builds the program or loads a matching cached binary.
See :doc:`guide/hardware` for the whole-deck measurements.

.. code-block:: python

   import davinci
   davinci.settings.device = "auto"       # the default; or "cpu", or "gpu"
   davinci.settings.gpu = "auto"          # the default; "off" keeps every command on the host

By default (``device = "auto"``, ``gpu = "auto"``) a run uses the machine's
OpenCL GPU wherever it is measured faster and the CPU everywhere else, with the
same answers either way. Every command answers on the host, as on a CPU run,
except that the one-layer distance checks (``space``, ``isolated``) run on the
C++ kernels' OpenCL device lane, and a net extraction joins its rings there,
each only where the machine's cached measurements predict a saving
(:attr:`davinci.Settings.gpu_distance_min_edges` is an optional restriction). The
measurements are per engine build: the first run of a new build on a machine
with an OpenCL GPU measures it once, in a child process of its own (a few
seconds; the run's own processes never open the driver to measure), and every
later run reads them; ``DAVINCI_OPENCL_RECALIBRATE=1`` measures again. On a
machine without a usable OpenCL GPU an ``"auto"`` run is a CPU run.
``device = "gpu"`` (or ``gpu = "on"``) asks for the device: every eligible
distance check and net join goes to it, whatever the measured costs predict (the
run's report still shows the measured device and CPU seconds of the last call);
where the OpenCL lane is unavailable the run computes on the CPU and says so once
in the log -- install or repair the OpenCL loader and the GPU driver. The
processes of a run share a card (a slot each in the lane's cache folder, as many
as the machine has threads), and the card's memory is divided among the live
holders. ``device = "cpu"`` or
``gpu = "off"`` (``DAVINCI_GPU=off``) keeps every command on the host and opens
no device library; the tests and CI name their path that way (``off`` for the
CPU path, ``on`` for the GPU path).

The default is ``"auto"`` (unless ``DAVINCI_DEVICE`` names another device):

.. doctest::

   >>> davinci.settings.device
   'auto'

.. note::

   **The word is ``"gpu"``, and ``"cuda"`` is refused** -- that name belongs to
   one vendor's backend, and this is the API a deck writes against. See
   :attr:`davinci.Settings.device` and :doc:`api/settings`.

.. _building-gpu-checks:

The GPU checks
^^^^^^^^^^^^^^

An answer must not depend on the device. Two checks show it on a machine with
an OpenCL GPU. They are run by hand, from the repository root with the
environment's interpreter -- **CI does not run them** (its runners have no
GPU):

.. code-block:: bash

   python -m testing.gpu_checks                          # both: gpuprobe, then unitsgpu-full
   python -m testing.gpu_checks gpuprobe                 # or one of them
   python -m testing.gpu_checks --log-dir DIR --opencl-device 5070

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - check
     - what it asserts
   * - ``gpuprobe``
     - One test (``testing/gpu/test_device_probe.py``), alone and first: the
       C++ route's OpenCL lane, set up on the GPU, takes one distance check end
       to end -- the edges uploaded, the kernels run, the rows read back -- and
       answers it itself (no check declined, no subject handed back to the CPU,
       no failed read-back, no rejected answer), with exactly the CPU kernels'
       rows. A failed probe means the GPU is not working, and no device test
       runs.
   * - ``unitsgpu-full``
     - The whole suite on the GPU: ``testing/unit``, ``testing/tools`` and
       ``testing/gpu`` with ``--device=gpu -n auto``. A ``--device=gpu`` run
       sets the lane up on one GPU without the speed test a production run
       makes, so every distance check and net join the lane can take is
       answered by the GPU and held to the suite's stored answers.
       ``testing/gpu/`` adds what re-running cannot show: that the lane took
       the work it should and nothing else (its call counts) and that its
       answers equal the CPU's exactly. Every test is traced for the lane's
       work (``testing/_devicetrace.py``), and a device answer that fails the
       host's validation fails the test.

Each check runs in its own process group under a wall-clock and a memory cap
(``--probe-cap-s``, ``--probe-cap-gb``, ``--suite-cap-s``,
``--suite-cap-gb``; by default 180 s and 4 GiB for the probe, 3600 s and
14 GiB for the suite; the memory is the group's proportional set size, a page
the workers share counted once, or its RSS with ``--mem-mode rss``), and
writes its log to ``--log-dir`` (a new folder under
the system temp otherwise). The summary gives ``PASS``, ``FAIL`` or ``SKIP``
for each check, with the pytest counts and the lane's totals -- calls
answered, checks declined, rejected answers -- and the exit status: 0 when
every check passed, 1 when one failed, 3 when one was skipped. A machine with
no OpenCL GPU gets ``SKIP`` with the reason, never a pass.

The GPU is ``--opencl-device`` (or ``DAVINCI_OPENCL_DEVICE``: a PCI address,
OpenCL ``platform:device`` indices or part of the device's name), else the
first GPU the machine probe lists, a discrete GPU before an integrated one; a
selector that names no device fails ``gpuprobe``. A GPU run starts at most
four test workers, each with its own OpenCL context. ``pytest testing
--device=gpu`` runs the same tests without the caps or the summary.

.. _building-6-a-coverage-build:

6. A local coverage build
-------------------------

A local coverage build (not run in CI). The native half needs
instrumentation, which is a different set of compiler flags, so keep it apart
from a normal build: ``build.sh --coverage`` uses the same venv unless
``--venv`` is given.

.. code-block:: bash

   ./build.sh --coverage --venv .venv-cov       # or, by hand, from python/:
   DAVINCI_COVERAGE=1 pip install . --no-build-isolation

``DAVINCI_COVERAGE=1`` instruments both halves of the core extension in one
pass, because they need different instruments: the C++ gets
``-fprofile-arcs -ftest-coverage`` for gcov, and ``_core.pyx`` gets Cython's
``linetrace`` directive with ``CYTHON_TRACE_NOGIL``, which is what lets
coverage.py's Cython plugin map the generated C++ back to the ``.pyx`` lines.
The build is ``-O0 -g``, deliberately: at ``-O3`` the inliner attributes a
line to whichever function it was folded into and the report stops meaning
what it says. ``davinci._kernel`` and the tool are built with the same
flags.

.. warning::

   A coverage build is for coverage and debugging **only**. Any timing taken
   from it measures the instrumentation -- a trace call per line -- not the
   engine.

.. _building-7-running-the-tests:

7. Running the tests
--------------------

.. code-block:: bash

   pytest testing -n auto                             # local CPU correctness run
   pytest testing/unit -q                            # correctness only, in one process
   pytest testing --device=gpu                        # optional: the same tests, on a GPU
   pytest testing --performance --perf-group=core     # the core benchmark group

CI runs the CPU correctness selection with its own worker budget, requires
zero skips and checks a minimum test count. Use ``--performance`` to add all
benchmarks or ``--perf-group PATH`` for a selected group.

The suite writes its own GDS and OASIS fixtures into a temp directory, so it
runs anywhere. Only the performance tree wants real layouts, and it *skips* --
naming the path it looked in -- rather than failing when they are absent. A
correctness run reports zero skipped tests: the device-only tests are
deselected rather than skipped when no device is asked for. Counts, budgets and
what each directory is for are in :repo:`testing/README.md`.

.. _building-8-the-command-line-tool:

8. The command-line tool
------------------------

``davinci-lyrdb2layout`` turns a marker database back into a layout without
holding either in memory at once:

.. code-block:: bash

   davinci-lyrdb2layout --report <x.lyrdb> --layout <original> --out <res.gds|res.oas>
                        [--format gds|oasis] [--layer-offset N] [--cell-prefix S]
                        [--jobs N] [--quiet] [--allow-empty]

``--format`` wins; without it the suffix decides, and GDS is the default for a
name that says nothing. Every option, a runnable round trip and the corpus
scripts are on :doc:`tools`.

.. _building-9-troubleshooting:

9. Troubleshooting
------------------

.. list-table::
   :header-rows: 1

   * - Symptom
     - Cause
     - Fix
   * - A compiler is killed (``Killed signal terminated program cc1plus``) or
       the build stops with no compiler error
     - Concurrent compiles can exceed available memory; per-compiler memory
       is not measured
     - ``DAVINCI_BUILD_JOBS=4 pip install .`` (any count that fits the memory)
   * - ``error: externally-managed-environment`` from ``pip install .``
     - The system Python refuses installs (PEP 668: Debian, Ubuntu 23.04+)
     - Install into a virtual environment: ``python3 -m venv .venv && source
       .venv/bin/activate`` first
   * - Edits have no effect
     - Stale ``build/``, ``_core.cpp`` or ``_kernel.cpp``
     - ``rm -rf build davinci/_core.cpp davinci/_kernel.cpp``, rebuild --
       ``build.sh`` does this every time for both generated sources
   * - ``build.sh``: *the compiler cannot build a C++20 program with OpenMP and zlib*
     - Missing compiler, ``libgomp`` or zlib headers
     - Debian/Ubuntu: ``apt install g++ zlib1g-dev``
   * - ``ImportError`` / segfault at import
     - A mixed package: Python from one build beside an extension from another
     - Clean rebuild and reinstall; never copy files into ``site-packages``
   * - ``ModuleNotFoundError: davinci._core``
     - Importing from inside ``python/``
     - ``cd`` somewhere else first
   * - ``error: ... requires C++20``
     - Compiler too old
     - GCC 11+ / Clang 14+
   * - A ``device = "gpu"`` run warns *the OpenCL device lane is off (...): the
       C++ route computes on the host*
     - No OpenCL GPU, or no OpenCL loader or driver. Setting the device checks
       only the word
     - Install or repair the OpenCL loader and the GPU driver (``install.sh``
       offers the loader)
   * - ``settings.device = "cuda"`` raises ``ValueError``
     - The API's word is ``"gpu"``
     - Use ``"gpu"``
   * - A command raises ``NotImplementedError`` on a hierarchical receiver
     - The native form does not support that receiver or placement
     - Read the named limitation; an explicit ``flatten()`` can help
       commands that support a flat receiver. Changing
       ``flat_ratio_force_flattening`` does not add a missing native form --
       see :ref:`syntax-deep-and-flat-where-a-command-runs`
   * - Perf numbers moving run to run
     - Concurrent load, cache state and available memory affect a run
     - Measure on a quiet machine and repeat the run

Still stuck? Open an issue with your compiler version, ``pip list``, and the
full build log -- the first failing compiler error is the one that matters,
not the last.

.. seealso::

   :doc:`getting_started/install`
      The short form of this page.
   :doc:`tools`
      ``davinci-lyrdb2layout`` and the corpus scripts the build installs beside
      the package.
   :doc:`api/settings`
      Every run setting, including :attr:`~davinci.Settings.device` and
      :attr:`~davinci.Settings.threads`.
   :doc:`internals/index` and :doc:`internals/cpp_route`
      What the two C++ trees and the Python packages hold, and how a command
      reaches the C++ kernels, for contributors.
   :repo:`testing/README.md` and :repo:`CONTRIBUTING.md`
      The suite's shape and the rules a change must keep.
