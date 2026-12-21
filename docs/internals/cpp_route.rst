The C++ route
=============

Geometry commands are answered in C++, by the commands' C++ route: the second
extension that holds the geometry, ``davinci._kernel``. A GPU run takes the
same route, and its kernels reach the device through their device lane
(OpenCL, or the CUDA driver where the build compiled it; :doc:`device_path`). This page is the C++ route: the extension, how a
command reaches it and what it answers.

.. contents:: On this page
   :local:
   :depth: 1

What answers a command
----------------------

The commands ``davinci._cppops.ROUTED_COMMANDS`` names are answered in
``davinci._kernel``; an argument form the route does not translate is
refused by the command's interface, with the command and the reason in the
message (`Interface refusals`_). On a GPU run the one-layer distance checks and
large net extractions may use the kernels' device lane; every other
command answers as on a CPU run. A deck names neither the route nor the lane:
a deck run takes the device from the runner's ``--device`` (``"auto"`` unless
given; :doc:`../guide/hardware`).

The second extension
--------------------

``davinci._kernel`` is built by ``python/setup.py`` from the ``src/kernel/`` tree,
beside ``davinci._core`` (the IO and hierarchy core, see :doc:`reader`).

.. list-table::
   :header-rows: 1

   * - ``src/kernel/``
     - holds
   * - ``api/`` (headers beside sources)
     - the handle types the binding owns: ``PolygonSet`` (a region),
       ``EdgeSet``, the layout cache, the component grouping and grid
   * - ``bridge/``
     - the route's own kernels between the binding and the geometry: ring
       streams and keyhole rings, the exact parallel boolean (``exact.cpp``),
       the sizer (``sizer.cpp``), edge clips, lines, booleans, meets and
       lengths, window areas, and the deep core's ``pair_polygons``,
       ``ring_tidy`` and ``edge_extend``
   * - ``checks/``
     - the distance kernels (width, space, notch, isolated, separation,
       overlap, enclosing, enclosed), the pair rules and the pipeline
   * - ``hier/``
     - the hierarchical drivers: the hierarchy index, the merge audit, the
       two-layer context pass, the halo map, the resolve, the lift of a deep
       ``&`` / ``-``, the hierarchical read merge, the image relation
       (:doc:`hierarchy`)
   * - ``geometry/``, ``operations/``, ``filtering/``, ``connectivity/``
     - the merger, healer, stitcher and boolean engine; edge operations and
       transforms; polygon, edge and hole relations; net components and the
       per-component antenna totals
   * - ``port/``
     - the native bodies of the commands moved from Python to C++, grouped
       by family (``p1`` to ``p8``)
   * - ``machine/``
     - the machine probe and the whole-column math interface with its
       optional library back ends
   * - ``common/``, ``io/``, ``spatial/``
     - the kernel's own types and numeric helpers, its stream reader and
       caches, the tiling managers
   * - ``tests/``
     - stand-alone C++ harnesses (the device lane's choice, cache and fork
       rules, the distance order)
   * - ``src/third_party/clipper2/`` (outside the kernel tree)
     - the vendored Clipper2 2.0.1 with the local patches 0001-0016 under
       ``patches/`` -- crossings rounded to nearest and exact integer areas
       among them, and 0011-0016 making the sweep linear on long rows of
       shapes; ``patches/README.md`` describes each -- and its licence in
       ``src/third_party/clipper2/LICENSE``

Two extensions and not one, because both trees define ``davinci::common``,
``davinci::io`` and ``davinci::geometry`` and one include path cannot hold
both; ``_kernel`` is compiled with hidden visibility, so only its module
init leaves the shared object. Both link the same system OpenMP runtime, so
one pool serves both extensions' kernels (:doc:`device_path`).

A ``Region`` of ``_kernel`` owns one ``PolygonSet``, an ``Edges``
one ``EdgeSet``. Region coordinates are int64 whatever the run width (Clipper2
``Point64``). The flat engine's ``EdgeSet`` uses int32. ``to_edges`` can
return int64 boundary columns for a region outside that range; a later
command requiring an ``EdgeSet`` refuses those coordinates.

How a command reaches it
------------------------

``davinci.cpproute.install()`` puts a dispatcher on every routed command, on
the facade class that defines it. The dispatcher hands the call to the mixins
of ``davinci.cpproute.CppLayer``:

.. list-table::
   :header-rows: 1

   * - module
     - answers
   * - ``_cppops.py``, ``_cppcmds.py``
     - the booleans (``&``, ``-``, ``|``, ``xor``), ``join``, ``sized``,
       ``holes``, ``ongrid``, ``polygons`` and the commands' shared argument
       translation
   * - ``_cppfilters.py``
     - the row filters (``with_*`` / ``without_*``, ``squares``,
       ``non_squares``, aspect ratios), the relational selectors
       (``interacting``, ``inside``, ``outside``, ``overlapping``,
       ``covering`` and their complements, ``inside_part`` /
       ``outside_part``), ``select``, ``to_edges`` and the edge commands
   * - ``_cppchecks.py``
     - the eight distance checks, with every option the kernels answer
   * - ``_cppgpu.py``
     - a GPU run's one-layer distance checks and net joins on the C++
       kernels' OpenCL device lane, where the cached measurements predict a
       saving (:attr:`~davinci.Settings.gpu_distance_min_edges` an optional
       restriction)
   * - ``_cppparted.py``, ``_cppheld.py``
     - a union kept as parts until a command needs its polygons; memory a
       read holds, released past a byte budget
   * - ``_cpphier.py``, ``_cpphier_cover.py``, ``_cpphier_join.py``,
       ``_cpphier_parts.py``, ``_cppmeets.py``, ``_cppboxes.py``,
       ``_cpphmerge.py``, ``_cppresolve.py``
     - the deep forms: cut layers kept at stored size, the cover route for
       abutting reads, joins of audited reads, the flat part of a
       hierarchical view, the halo map / resolve / lift in C++
       (:doc:`hierarchy`)
   * - ``cppnets.py``
     - net extraction: flat copies labelled by one C++ union-find

Routed commands translate deck arguments and call the geometry kernels in
C++. A geometry result can be a plain ``Layer`` or a specialized subclass.
For example, a distance check returns an edge-pair layer, while ``andnot``
returns a pair of layers. See the return type for the individual command.

A ``CppLayer`` holds a native handle and can materialize columns on first
access. Python adapters sometimes inspect or convert full NumPy columns
between commands. For example, converting edge pairs to polygons checks
coordinate bounds before narrowing the columns. A generated layer can retain
its cell attribution or hold projected rows in the selected top cell's frame.
The report writer uses that attribution (:doc:`writer`).

**The read.** ``Layout.read_layer`` returns the product's read wrapped in a
``CppLayer``; its handle is built when a routed command first needs it, by
flattening the stored rows and merging them in C++ -- unless the deep forms
keep the rows stored (the merge audit, the cover route, the lift; see
:doc:`hierarchy`). Merged semantics hold: every handle a command reads is
merged.

Interface refusals
------------------

A call the route does not translate is handed to the command's interface,
which raises an error naming the invalid or unsupported form. No geometry
is computed there. ``davinci.cpproute.route_counts()`` returns
``{"cpp": {name: n}, "fallback": {name: n}}``: the ``fallback`` key counts
these refused calls. ``davinci.cpproute.log_summary()`` writes the counts to
the run log on demand, and a routed run prints the summary at exit.

The run's read columns and materialised answers are NumPy arrays or native
buffer views. Argument validation lives in ``_hostforms.py`` and the
command interfaces; the ``_port_p1_cmds.py`` through ``_port_p8_cmds.py``
adapters hand supported forms to compiled kernels.

The exact parallel boolean
--------------------------

A flat boolean of large operands is split into independent clusters -- groups
of polygons whose bounding boxes touch -- and the clusters run in parallel, a
task per cluster, split further per subject polygon when one cluster is too
large (such a task keeps only the other operand's polygons that can touch its
subject). The heavy tasks, largest first, go to the first few threads only and
are bounded in flight by a budget of listed vertices, so the peak memory does
not grow with the team; light tasks fill the other threads meanwhile.
Clusters, not tiles: two clusters cannot interact, each is one exact
Clipper2 call, nothing is cut at a tile edge, so no seam has to be stitched;
the output keeps the clusters' order of first appearance, so it does not
depend on the thread count (``src/kernel/bridge/exact.hpp``).

Tests
-----

``testing/unit/test_cpproute*.py`` hold the route's answers on fixed
operands; ``test_cpphier*.py``, ``test_cppresolve_halo.py`` and
``test_cpplift.py`` the deep forms; ``test_cpp_nets.py`` the extraction;
``test_exact_boolean_*.py`` hold the parallel boolean's rows identical under
every thread count and task budget.

.. seealso::

   :doc:`hierarchy`
      The deep forms, and the parts of them that run in C++.
   :doc:`device_path`
      The OpenCL device lane and the shared thread pool.
   :doc:`../guide/settings`
      ``device`` and ``gpu_distance_min_edges``.
