.. _usage-17-logging:

Logging output
==============

Where the engine says what it is doing, and how to hear it. The engine
writes nothing to stdout of its own. Its Python diagnostics go to Python's
logging under the ``davinci`` logger, silent until you configure a handler.
Three things go to **stderr** regardless: the compiled reader's short summary
of every open and every layer read; ``[FLAT]`` lines for instrumented region
and cached host-view builds (``DAVINCI_FLAT_LOG=0`` silences them); and, at
exit, the route summary saying which commands the C++ route answered.

The ``davinci`` logger
----------------------

.. code-block:: python

   import logging

   logging.basicConfig(level=logging.DEBUG)
   logging.getLogger("davinci").setLevel(logging.DEBUG)

What it reports, by level:

- **INFO**, once per run, when the thread rule runs (a :func:`davinci.run_setup`
  call): ``run setup: {...}`` -- the
  device, the thread pool and the ceilings the run chose (the dictionary
  :func:`davinci.run_setup` returns), and, for ``device = "auto"``, that it
  resolved to the CPU. On a GPU run, the OpenCL lane's choice per operation
  and whether the lane is eligible.
- **WARNING**: a GPU run that finds no GPU reachable.
- **DEBUG**: the engine's own heap bookkeeping. The C++ kernels' own profiling is the development switches of
  :ref:`usage-environment-variables`.

The records come from the ``davinci`` logger and its children (such as
``davinci.heap`` and ``davinci.native``), so a handler on ``davinci`` receives
them all; a level on ``davinci`` alone leaves the rest of your application's
logging as it was.

Flattening lines and the on-demand summary
------------------------------------------

The C++ route's instrumented region builds and cached host-view builds emit
``[FLAT]`` lines to stderr: the layer, the command that asked, the
reason, the stored rows and cells, the flat rows and points, the estimated
bytes, the build time, the resident memory before and after, and the process
id. Reusing a cached copy prints nothing. Direct polygon ``flatten()`` calls
and property-row projections do not emit these events, so the totals below
do not count those paths. ``DAVINCI_FLAT_LOG=0``, set before the import,
silences these lines.

A deep command's resolve -- the rows of a hierarchical layer grouped by
contact somewhere in the projection and copied into their groups' frames,
which is how a merge, a union, a labelled merge or a sizing on a deep layer
turns hierarchy into placed copies without a region build -- emits the same
line when it made copies, its reason ``resolve at halo <dbu>: rows copied
into their groups' frames``, and after the memory the resolve's own facts:
``resolve_halo`` (dbu), ``resolve_pairs`` (stored-row pairs in contact) and
``resolve_lattice`` (array rows that raised a group's frame). ``flat_rows``
over ``stored_rows`` is the expansion: a standard-cell layer whose rows touch
their neighbours' in every row of cells reads as thousands of stored rows in
and millions of copies out. A resolve that copied nothing is silent, and the
totals below do not count these lines: they count region and host-view
builds, and a deep answer that stays in its frames made none.

With ``DAVINCI_COMMAND_PROFILE=1`` each outermost command's ``[CMD]`` line
also carries ``rss_mib=<before>-><after>`` and ``hwm_mib=<peak>`` -- the
process's resident memory around the command and its resident high-water
mark after it -- so a run's memory peak is attributed to the command that
set it (``python -m testing.gpu_checks profile`` prints both per command). ``davinci.cpproute.log_summary()`` writes,
when called, ``[ROUTE]`` lines -- the C++ answers, the calls refused by
a command's interface, and the hierarchy drivers' declines by reason -- and one with this
process's flattening totals:

.. code-block:: python

   import davinci

   layer = davinci.Layout("demo.gds").read_layer(8, 0)
   layer.merged()
   layer.space(0.5)
   davinci.cpproute.log_summary()

prints, among the reader's lines (abridged from 1.3.1; the times, memory and
process id vary):

.. code-block:: text

   [davinci] [FLAT] layer=8/0 cmd=merged why=unknown stored_rows=5 cells=2 flat_rows=10 flat_points=52 bytes=1472 seconds=<seconds> rss_mib=<before>-><after> pid=<pid>
   [davinci] [ROUTE] cpp: 2 calls (merged 1, space 1) pid=<pid>
   [davinci] [ROUTE] fallback: 0 calls () pid=<pid>
   [davinci] [ROUTE] hier: 0 calls () pid=<pid>
   [davinci] [ROUTE] refused: 1 calls (reuse too small 1) pid=<pid>
   [davinci] [ROUTE] flat: 1 events bytes=1472 seconds=<seconds> pid=<pid>

The machine lines are on demand too: ``davinci.machine.log_lines()`` returns
the ``[MACHINE]`` and ``[RES]`` lines (the probed machine and the resource
budget), and the ``log_lines()`` of a router from
``davinci.machine.math_router()`` returns its ``[MATH]`` lines (the
whole-column math back ends made or not, and the one chosen per operation).
The engine does not install such a router on its own; the whole-column math
then runs on the built-in CPU code. :doc:`hardware` covers the machine probe.

The route summary
-----------------

A run that sent any command through the C++ route prints, at exit, to
stderr: the calls the C++ route answered and the calls refused by a
command's interface, by command:

.. code-block:: text

   davinci.cpproute cpp: <total> calls (<command> <n>, <command> <n>, ...)
   davinci.cpproute fallback: <total> calls (<command> <n>, ...)

A GPU run that used the OpenCL lane adds one ``davinci.cpproute device lane:``
line (calls answered, declined, subjects handed back, markers, rejected
answers, and the device).

The same counts are a dictionary in Python, ``davinci.cpproute.route_counts()``
-- ``{"cpp": {name: n}, "fallback": {name: n}}``. ``fallback`` counts
interface refusals. This is how a test or a
harness asks whether the C++ route answered a command (:doc:`../internals/cpp_route`).

What the reader prints
----------------------

Opening a layout and reading a layer print a few lines to **stderr**,
regardless of the logging configuration -- the probe's findings, the
coordinate width, the top cell, the placement counts and the per-cell totals
of each layer. Opening ``demo.gds`` and reading 8/0 (1.3.1):

.. code-block:: text

   [davinci] probed demo.gds: 2 cells, 97 records, 42 payload bytes skipped, dbu 1000, widest |coord| 23,000
   [davinci] gds: coordinate width int32 -- the format's own (R9)
   [davinci] top cell TOP
   [davinci] gds instances: 2 SREF + 1 AREF records -> 2 + 1 rows
   [davinci] cell_trans: 2 unique (cell, transform) combinations
   [davinci] layer 8/0 cell CHILD: 1 polygons, 4 vertices
   [davinci] layer 8/0 cell TOP: 4 polygons, 30 vertices
   [davinci] layer 8/0 TOTAL: 5 polygons, 34 edges, from 2 cells

A malformed-input finding appears there too, as ``[davinci] WARNING: ...``,
under the ``"warn"`` policy; the ``"error"`` policy raises instead and
``"ignore"`` stays silent (:doc:`settings`).

.. note::

   Redirect stderr when a wrapper parses the engine's stdout; nothing the
   engine prints there is meant to be parsed, and the numbers a deck needs
   are all available as values -- :attr:`~davinci.Layer.size`,
   :meth:`~davinci.Layer.count`, :meth:`~davinci.Layer.area` -- rather than
   as text.

.. seealso::

   :doc:`settings`
      The malformed-input policies that decide whether a finding is logged,
      ignored or raised.
   KLayout
      KLayout's DRC engine prints its per-rule progress with ``log`` /
      ``info`` and ``verbose``; Davinci has no per-rule logging of its own --
      a deck logs with Python's ``logging`` around its calls.
