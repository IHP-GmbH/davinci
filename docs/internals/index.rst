Internals
=========

These pages are for people changing the engine rather than using it. They say
what each component is, which files hold it, the invariants a change there
must keep, and where the tests that guard it live. Everything on them is read
from the source tree; where a module's own docstring says it best, it is
quoted.

C++ reads the layout and holds the hierarchy. The commands are answered in C++
as well -- the geometry core in the second extension, ``davinci._kernel`` (the
C++ route; on a GPU run its kernels reach the device through an OpenCL lane).
So the engine has three parts:

- The **IO and hierarchy core** (``src/core/``, headers beside sources),
  built into ``davinci._core``: probes and parsers, the layout database, the
  placement tree, the struct-of-arrays tables, the ``.lyrdb`` and OASIS/GDS
  writers. ``_core.pyx`` is its Cython binding.
- The **geometry core** (``src/kernel/``, with Clipper2 vendored under
  ``src/third_party/clipper2``), built into ``davinci._kernel``: booleans,
  sizing, selectors, edges, the distance checks, nets, and the C++ forms of the
  deep core. ``_kernel.pyx`` is its binding; ``cpproute.py`` and the
  ``_cpp*.py`` modules route commands to it (:doc:`cpp_route`).
- The **Python package** (``python/davinci/``): the command surface a deck
  calls (``layer.py`` and the family modules beside it -- ``selects.py``,
  ``builders.py``, ``checks.py`` and the rest, registration facades whose
  validating interfaces live in ``_command_bodies/``), the resource readings in
  ``host.py``, the argument forms in ``_hostforms.py``, and the native
  hierarchy-table adapters in ``_cpphier_tables.py``. Geometry and hierarchy
  traversal run in the compiled extensions; the interfaces validate calls
  and wrap handles and columns.

.. list-table::
   :header-rows: 1

   * - where
     - holds
     - page
   * - ``src/core/io``
     - the probes, parsers, the stream hopper, gzip; the ``.lyrdb``, GDS and OASIS writers
     - :doc:`reader`, :doc:`writer`
   * - ``src/core/hierarchy``
     - the layout database, the layer reader and decoders, the per-layer tables, registries and ids, the placement tree, the lift route's compiled walk
     - :doc:`reader`, :doc:`hierarchy`
   * - ``src/core/geometry``
     - the OASIS polygon bucket and the path stroker
     - :doc:`reader`
   * - ``src/core/common``
     - the integer types, the run-wide coordinate width, settings, the run log, the OpenMP failure channel
     - :doc:`reader`
   * - ``src/tools``
     - ``davinci-lyrdb2layout``, the one compiled program
     - :doc:`writer`, :doc:`../tools`
   * - ``python/davinci/_core.pyx``
     - the binding: ``Layout``, ``Report``, ``report()``, ``apply_settings()``, the native OASIS writer entry
     - :doc:`reader`, :doc:`writer`
   * - ``src/kernel/``
     - the geometry core: the route's bridge kernels, the distance checks and their OpenCL lane, the hierarchical drivers (merge audit, context pass, halo map, resolve, lift, the merge under bending placements), net components and the machine probe
     - :doc:`cpp_route`, :doc:`hierarchy`, :doc:`device_path`
   * - ``src/kernel/tests``
     - stand-alone C++ harnesses of the kernel (the device lane's choice and cache, the distance order)
     - :doc:`cpp_route`
   * - ``src/third_party``
     - vendored code with its licence text beside it: Clipper2 2.0.1 (``clipper2/``, Boost Software License 1.0, with the local patches 0001-0016 described in ``patches/README.md``)
     - :doc:`cpp_route`
   * - ``python/davinci/_kernel.pyx``
     - the second binding: ``Region`` and ``Edges`` handles, the hierarchical drivers' entry points
     - :doc:`cpp_route`
   * - ``python/davinci/cpproute.py``, ``_cpp*.py``, ``cppnets.py``
     - the C++ route: the dispatcher, the command bodies, the deep forms at stored size, net extraction
     - :doc:`cpp_route`, :doc:`hierarchy`
   * - ``python/davinci/_command_bodies``
     - the command bodies
     - :doc:`../execution/index`
   * - ``python/davinci/host.py``, ``python/davinci/_hostforms.py``
     - run resources and validated argument forms
     - :doc:`cpp_route`
   * - ``python/davinci/_cpphier_tables.py``
     - layout columns adapted for the compiled hierarchy drivers
     - :doc:`hierarchy`
   * - ``python/davinci/arrays``
     - the column blocks a layer hands out
     - :doc:`reader`
   * - ``python/davinci/writer``
     - the report's text values, the writer calibration, the OASIS writer's Python face
     - :doc:`writer`
   * - ``testing/``
     - the suite: ``unit/`` (correctness, own fixtures), ``gpu/`` (the device proofs), ``tools/`` (the installed binary), ``performance/`` (benchmarks over a corpus); the harness modules beside them (``_devicetrace.py``, ``_runtemp.py``, ``_fastsel.py``)
     - every page

Four rules hold everywhere, and each has a defect behind it; the contributor
guide states them in full and the pages here say what they mean for their
component:

1. **Coordinates are integers.** Every stored ``x`` and ``y`` follows the
   run's integer width, int32 or int64, initially chosen at open and
   promoted to int64 when a later coordinate requires it; guards raise on
   overflow rather than wrapping. Floating point is confined to the few places
   a new coordinate cannot be exact -- a non-orthogonal transform, an angle, a
   sloped edge's offset in the C++ sizer -- and such a coordinate is rounded to
   an integer exactly once.
2. **No Python loop walks array data.** A loop is either bounded by a count
   visible in the source or carries a ``# loop-ok: <reason>`` marker naming
   what bounds the loop (a review rule; no test enforces it).
3. **Never flatten behind the caller's back.** An array reference is never
   expanded into placements, and a command declares its deep form or refuses
   by name. The C++ route answers on a layer's flat
   merged region where nothing keeps its rows stored -- a choice made per read
   and measured (:doc:`cpp_route`, :doc:`hierarchy`) -- and nets are extracted
   flat there by design.
4. **Memory is returned, not merely freed.** A release hands pages back to
   the operating system; intermediate data stays in RAM and only output goes
   to disk.

.. toctree::
   :maxdepth: 1

   reader
   writer
   hierarchy
   cpp_route
   device_path

.. seealso::

   `CONTRIBUTING.md <https://github.com/mabrains/davinci/blob/main/CONTRIBUTING.md>`_
      The workflow, the four rules in full, the coding style the
      repository's checks enforce, and how tests are written.
   :doc:`../building`
      The build, and the clean ritual every rebuild starts with.
   :doc:`../api/index`
      The public surface these internals implement.
