Install davinci
===============

Davinci is C++20 under two Cython extensions -- ``davinci._core`` (IO and
hierarchy) and ``davinci._kernel`` (the C++ geometry) -- with a
Python package on top. To use Davinci, run ``install.sh`` (from a release
bundle it installs a prebuilt wheel; its guide is ``docs/INSTALLING.md`` in the
repository). This page is the shortest path to a development build from
source, with the test tools; :doc:`../building` is the full reference for
everything else (the package alone, the GPU, the local coverage build,
every option of the build script, troubleshooting).

.. contents:: On this page
   :local:
   :depth: 1

Requirements
------------

.. list-table::
   :header-rows: 1

   * - you need
     - minimum
     - why
   * - Python
     - 3.10 (development happens on 3.14)
     - the package and the build
   * - a C++ compiler
     - GCC 11 or Clang 14
     - C++20: ``<concepts>``, ``<span>``, designated initialisers
   * - Python development headers, ``venv``
     - --
     - to compile the extensions into a virtual environment
   * - ``zlib`` headers and OpenMP (``libgomp``)
     - --
     - the reader inflates gzip, the C++ kernels run parallel
   * - package-index access
     - first build only
     - ``numpy`` and the build tools are downloaded

Check the compiler before anything else:

.. code-block:: bash

   c++ --version                                  # must accept -std=c++20
   python3 -c "import sys; print(sys.version)"    # 3.10 or newer

A GPU is optional. The commands are answered in C++, on a CPU run and on a GPU
run alike. Nothing is compiled for the GPU: the device is a runtime setting
(:attr:`davinci.Settings.device`). A GPU run reaches the device through the
C++ kernels' OpenCL lane for eligible one-layer distance checks and net joins
(:doc:`../guide/hardware`).

The recommended build
---------------------

From the repository root:

.. code-block:: bash

   git clone https://github.com/mabrains/davinci.git
   cd davinci
   ./build.sh

The script checks the toolchain, creates a virtual environment at ``./.venv``,
installs the runtime and test requirements, removes the
stale build tree, compiles both extensions and the ``davinci-lyrdb2layout``
tool on every CPU but one, installs them, and verifies the import from a
neutral directory. It stops at the first failure and names the step.

One variant is worth knowing on day one:

.. code-block:: bash

   ./build.sh --test          # also run the whole suite, in parallel, at the end

Rebuilding after a change is the same command again -- ``./build.sh
--skip-deps`` when only davinci changed. The complete option table is in
:ref:`building-one-command`.

Building by hand
----------------

The script's steps, as the commands it runs:

.. code-block:: bash

   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements-test.txt       # runtime + build + test tools

   cd python
   rm -rf build davinci/_core.cpp davinci/_kernel.cpp   # ALWAYS -- see the warning
   pip install . --no-build-isolation

.. warning::

   **Clean before every build.** setuptools does not track headers, Cython
   regenerates ``_core.cpp`` and ``_kernel.cpp`` on timestamp rather than
   on content, and two environments can share ``python/build/``. Skip the
   ``rm -rf`` and a header change silently reuses the old objects, so your
   fix appears to do nothing. :ref:`building-3-always-clean-first` has the
   three cases in detail.

``--no-build-isolation`` is deliberate: the build runs against the Cython and
setuptools that ``requirements-test.txt`` installed into the venv rather than
whatever pip would fetch into a throw-away environment. It also means pip
will not supply the build tools, which is why that file lists them.

The package alone, without the development tools, is a plain install from
``python/`` into a virtual environment (a system Python on Debian or Ubuntu
refuses ``pip install`` outright):

.. code-block:: bash

   python3 -m venv ~/davinci-venv && source ~/davinci-venv/bin/activate
   pip install .              # the engine, with numpy

See :ref:`building-package-alone`. On a machine with many CPUs and little
memory, ``DAVINCI_BUILD_JOBS=4`` before the command keeps the compilers
within it (:ref:`building-every-cpu-but-one`).

Verify the install
------------------

Import from **outside** ``python/`` -- from inside the source directory Python
picks up the source tree instead of the installed package, and the extension
is not there:

.. code-block:: bash

   cd ..                                        # anywhere but python/
   python -c "import davinci; print(davinci.__version__)"
   davinci-lyrdb2layout --help

A working install answers a few questions without opening a layout. The
process-wide settings object is the first thing to look at, because it is the
only configuration surface the engine has (``DAVINCI_DEVICE`` sets one of its
defaults):

.. doctest::

   >>> import davinci
   >>> davinci.settings.device
   'cpu'
   >>> davinci.settings.threads is None      # the engine sizes the pool itself
   True

.. note::

   ``ModuleNotFoundError: davinci._core`` right after a successful build almost
   always means the import ran from inside ``python/``. Change directory and
   try again before rebuilding anything.

Next
----

:doc:`first_run` writes a complete rule run against a small layout and opens
the result in KLayout.

.. seealso::

   :doc:`../building` -- the build reference: every option of ``build.sh``, the
   GPU, the local coverage build, running the tests, and
   the troubleshooting table. :doc:`../tools` -- the ``davinci-lyrdb2layout``
   tool the install puts on your ``PATH``.
