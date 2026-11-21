The reader
==========

The reader is the C++ half of the engine that turns a GDSII or OASIS file into
the struct-of-arrays tables every command runs over. It is lazy by
construction -- opening a layout **probes** the file for its cells and
placements without decoding geometry, and a layer is decoded only when a deck
asks for it -- and it is integer end to end: a coordinate is an integer from
the input byte stream through every predicate. This page is what a contributor
touching input handling must know: which file does what, the invariants that
hold the design together, and where the tests are.

.. contents:: On this page
   :local:
   :depth: 1

What opening a layout does
--------------------------

Opening a layout probes its structure and statistics before a layer read
materializes geometry tables. A GDS record carries its own length, so the
probe walks record headers, reads ``UNITS``, structure names and the
``SNAME`` references used to find the top cell. It also reads GDS ``XY``
payloads for coordinate maxima, vertex and element counts, local boxes and
area statistics; geometry payloads are not categorically skipped. An OASIS
record is *not* length-prefixed, so a separate probe parses its grammar and
keeps an index of the cells.

The format is settled by the first bytes, not the file name, and compression
is detected from the gzip magic the same way: zlib's ``gzFile`` reads a plain
file transparently as well as a gzipped one, so ``.gds``, ``.oas`` and their
``.gz`` forms share one forward cursor with a 32 KiB inflate window and one
buffer, whatever the file's size.

The probe's products are the run's facts: the cells and their names, the
placement tables exactly as the file states them (one row per ``SREF``, one
row per ``AREF`` with its lattice kept symbolic; a placement whose origin or
array step lies past the narrow bound below promotes the run to int64 at open,
before any layer is read; later decoded coordinates can still require
promotion), the uniquified
``(cell, transform)`` variants, the per-cell byte spans where each cell's
geometry lives, and the widest coordinate seen. The Python
:class:`davinci.Layout` retains the child/parent edge columns, settles the
top and computes ``hier_depth``, the shallowest level of each cell from that
top. ``cell_graph``, a native CSR over cells with duplicate-edge
multiplicities, is constructed on first access. For the top choice: one top in
the file and it is used, several and no choice given is a hard stop, because
the choice changes every downstream answer.

Reading a layer
---------------

:meth:`davinci.Layout.read_layer` decodes one ``(layer, datatype)`` pair into
**that layer's own tables**: one polygon table and one vertex table per layer,
not one for the design, so reading layer 34 fills layer 34's tables and
touches no other layer's. Placements are the exception and stay design-wide,
because a placement carries a cell and no layer at all. The decoder reads one
cell's rings for a set of layer keys from that cell's byte span, in the cell's
own frame, before any merge; it is one dispatch point for both formats, which
is what keeps a report written from OASIS from silently coming out empty.

The tables are struct-of-arrays so that every column is a contiguous buffer a
NumPy array wraps **without a copy**; that is the whole reason geometry is
stored this way, and it is why the columns a :class:`davinci.Layer` hands out
(``x``, ``y``, ``sizes``, :class:`davinci.PolygonArray`'s flags) are views
onto the engine's memory rather than copies. They are NumPy arrays on a CPU
run and on a GPU run alike (:doc:`device_path`). Two consequences follow:

- **The edges are not stored.** One row per vertex, in ring order, first
  point not repeated; the ring closes implicitly. Storing ``(x1, y1, x2, y2)``
  per edge would write every interior vertex twice and add an owner column --
  24 bytes per edge at int32 against 8 per vertex -- so an edge is vertex
  ``i`` to ``i+1`` of the same ring, built when wanted as a shift, not a
  table. :meth:`davinci.Layer.edges` derives them; :meth:`davinci.Layer.to_edges`
  is the explicit materialisation.
- **A layer is read once per layout.** Two handles onto one buffer is the
  shape of a use-after-free, so a second ``read_layer`` of a layer already
  read is refused. Keep and reuse the layer you have, or open the file again
  as a separate :class:`davinci.Layout`: ``forget()`` on a layer read from
  the file returns ``None`` and leaves it valid, so it does not make a second
  read possible.

.. doctest::

   >>> layout = davinci.Layout("demo.gds")
   >>> layout.coord_width, layout.dbu
   ('int32', 1000)
   >>> metal1 = layout.read_layer(8, 0)
   >>> metal1.sizes
   array([ 4, 12, 10,  4,  4], dtype=uint32)
   >>> layout.read_layer(8, 0)
   Traceback (most recent call last):
   RuntimeError: layer 8/0 has already been read (5 polygons) ...

Neither format has a hole record: a polygon with one arrives as a single
closed outline with a cut line stitched from the outer boundary to the inner,
so the loop visits one vertex twice. Nothing is removed or reordered, and the
``ring`` flag of :class:`davinci.PolygonArray` reports it. Paths are stroked
into polygons by the engine's own stroker -- a square-ended path becomes one
mitred offset ring, which is what KLayout draws -- and zero-width paths are
dropped rather than read, under a policy the caller chooses
(:attr:`davinci.Settings.on_zero_width_path`). Source properties (GDS
``PROPATTR``/``PROPVALUE``, OASIS ``PROPERTY``) are skipped for stream
alignment and never retained: they are not geometry and the engine reasons
about none of them.

A layer's identity is the **triple** ``(layer, datatype, type)``: layer 63/0
read as geometry and 63/0 read as text are two layers with two ids and two
sets of tables, so forgetting one leaves the other alone. Everything
downstream carries the dense ``lay_id``, never the triple.

The invariants
--------------

**Integers, always.** Every coordinate is an integer (the engine's
arithmetic contract, stated at the top of ``src/core/common/types.hpp``);
int64 is the widest stored value. A wider intermediate is used only where a
product of coordinate differences needs it -- ``__int128`` in a handful of
C++ sites (the lift walk's bin widths in ``src/core/hierarchy/lift_walk.cpp``, the
geometry core's exact predicates and sizer), each answering back at int64. An
angle may be floating point, but any coordinate produced from one is rounded
to an integer exactly once. The ``dbu`` itself is held as an
integer -- database units per micron -- because a float ``dbu`` would put a
float upstream of every coordinate in the run.

**One coordinate width for the whole run.** The width is either int32 or
int64 -- never per row, never per batch -- chosen at load from what the probe
could see, and it may be **promoted** from int32 to int64 exactly once if a
coordinate later turns out not to fit. It is never demoted. The invariant is
not "the width never changes" but *at every instant, every column in the run
has the same width*: promotion is a single all-columns operation, which is why
the arrays are constructed from a width and expose ``promote()`` rather than a
setter. The initial rule is format-dependent: GDS geometry starts at int32
because its XY records contain signed 32-bit integers; placement origins or
array steps outside the narrow arithmetic window can promote it during open.
For OASIS, ``select_coord_width`` compares twice the probed maximum with
``2**29`` and starts at int64 when that safety-factor test fails. This
heuristic does not replace later promotion checks. The narrow window is an
arithmetic guard, not a universal GDS initial-width test. A magnitude of
``2**29`` database units at dbu 1000 is about 53.687 cm
(``2**29 / 1000 / 10000``); about 107 cm is the full signed span.

**A promotion keeps the narrow buffers it replaces.** A layer read hands its
columns to Python as zero-copy views, and a layer read before the promotion
(with everything derived from it) holds those views for the rest of the run.
So the widened column keeps its old int32 buffer beside the new int64 one
rather than freeing it: the old views go on reading the same values, at int32,
while every read after the promotion -- a layer read for the first time
after it -- is int64. Freeing it would leave them reading released heap: a
one-square layer would read back as the next allocation's bytes and silently
lose its overlap with a later layer. The kept buffer costs 4 bytes per value of the columns that existed at
the promotion and is released with the layer (``forget``) or the layout; a run
that never promotes keeps nothing.

**A view holds the database it views.** The ``Layout`` the wrapper holds does
not own its database directly: a small ``EngineMemory`` object does, and the
``Layout`` and every zero-copy column view it hands out hold it (each view's
``base`` reaches it). The database is deleted when the last of them goes, so a
bare ``layer.x`` kept after its layer and its layout are dropped reads the
values it was taken with, where a view of a freed block would read whatever
the heap put there next. The owner is a separate object, not the ``Layout``,
because the ``Layout``'s reference store and placement cache hold views: a
view holding the ``Layout`` would close a reference cycle, and a dropped layout
would keep its database until the cyclic collector ran.

**A view holds its layer's tables too.** A release by name (the layout's
``_forget``) drops one layer's tables while the database lives on, so the
views of a read layer hold a per-layer ``LayerMemory``, which holds the
``EngineMemory`` in turn. The release invalidates the layer handles over the
tables, a flatten answer that views them (rows already flat are not copied),
and -- through the answer they copied -- the hollow handles of those commands,
so any use through a ``Layer`` raises. A bare view cannot be invalidated, so
when one is still alive the release does not free the tables: it detaches
them from the database (``LayoutDatabase::detach_layer``, a pointer move) into
that ``LayerMemory``, which frees them with the last view. A re-read of the
layer builds new tables meanwhile; freeing them instead would let a held ``x``
read changed values and a re-read land in the block the held view still
points at. The cost is the layer's own tables (every column of that layer, never another
layer's) for as long as the caller holds the view, and one small object per
read layer; with no view alive the release frees at once, as before.

**The variant table is copied, not viewed.** ``cell_trans_columns()`` is the
one table handed out as copies. A layer read interns the identity variant of
every cell it finds content in, so the variant registry grows during a run and
its vectors reallocate; holding the database alive does not keep the block an
old view pointed into (600 cells placed R90, 1/0 read, the table taken, 2/0 to
5/0 read: the registry grows from 721 to 1201 variants, and a view would read
another allocation's values). ``_core.pyx:cell_trans_columns`` copies four
columns: ``cell`` (uint32), ``mag`` and ``angle`` (float64), and ``mirror``
(bool). Their payload is 21 bytes per variant (4 + 8 + 8 + 1), before array
and allocation overhead; the total depends on the variant count.

**And the layers made before it are brought to the run's width.** The
commands take every operand at one width, so a layer still at int32 beside
int64 ones is widened on its next use after the promotion. The promotion
itself rebinds every read layer's registry record to int64 views of the
widened tables (no copy) and drops the layout's placement-tree and flatten-plan
cache; a read layer then takes its record's views, while a generated layer --
a boolean or sizing made before the promotion -- is widened once (8 bytes per
value) and the copy replaces its record's columns, so references into it and
copies of it share that one column. Caches computed from the int32 columns
(bounding boxes, the flatten plan, merge groups) are dropped and rebuilt at
int64. A view someone took before the promotion is not touched and
stays right on the kept buffer. A run that never promotes pays one width test
per access.

**A garbage record throws; nothing is repaired.** A file that lies about
itself is worth knowing about, so the C++ side raises on a record it cannot
parse. The four finding policies (:attr:`davinci.Settings.on_zero_width_path`,
:attr:`~davinci.Settings.on_degenerate_ring`,
:attr:`~davinci.Settings.on_collinear_ring`,
:attr:`~davinci.Settings.on_malformed_xy`) decide whether a finding the reader
can read past is logged (``"warn"``, the default), passed over silently
(``"ignore"``) or refused (``"error"``, the only one that throws); none of
them changes the geometry that is kept. There is one way out of an OpenMP region for
an exception -- the failure channel in ``src/core/common/region_failure.hpp``
-- because an exception unwinding past a parallel loop body is caught by
nothing and takes the interpreter down with it.

**Struct-of-arrays, not array-of-structs.** Columns are handed to NumPy as
views; an interleaved layout cannot be. A new table must be constructed from
the run's width and must keep every column contiguous.

**Settings come from Python.** Every setting is set from Python before a run
starts (:class:`davinci.Settings`) and mirrored into the core through
:func:`davinci.apply_settings`. The reader also directly reads the diagnostic
switch ``DAVINCI_OPEN_PROFILE`` in ``src/core/hierarchy/layout_database_probe.cpp``.
Environment variables give settings their defaults (``DAVINCI_DEVICE``,
``DAVINCI_GPU_DISTANCE_MIN_EDGES`` and the others the settings guide lists),
and an assignment wins; the rest are development and diagnostic switches
(:doc:`../guide/settings`). The run log is product output,
not instrumentation: it reports what the engine read, unconditionally, on
stderr, so a script capturing engine output on stdout is not disturbed.

.. warning::

   A new reader path must reject malformed input rather than repair it with
   rounding, must preserve cell-local coordinates (a polygon is stored once,
   in its own cell's frame, however many times the cell is placed), and must
   keep the column layout suitable for zero-copy views. Prefer a C++ change
   only for a reader defect or a demonstrated hot spot, and A/B-test it.

The files
---------

.. list-table::
   :header-rows: 1

   * - file (headers and sources share ``src/core/``)
     - holds
   * - ``io/layout_probe``
     - format detection from the first bytes; the GDS probe that hops header to header
   * - ``io/oasis_probe``, ``io/parsers/oasis_index``, ``io/parsers/oasis_substrate``
     - the OASIS probe: record boundaries by grammar, the cell index, the substrate the decoder reads from
   * - ``io/parsers/gds_parser``
     - GDS record headers and payloads
   * - ``io/stream_hopper``, ``io/stream_reader``, ``io/gzip_utils``
     - the forward cursor over a plain or gzipped file; compression detected from the magic bytes
   * - ``hierarchy/layout_database``, ``hierarchy/layout_database_probe``
     - the opened design: cells, byte spans, placements, the AREF lattices as integer deltas, the coordinate width, ``malloc_trim`` on release
   * - ``hierarchy/layer_reader``, ``hierarchy/cell_layer_decoder``, ``hierarchy/oasis_hierarchy_reader``
     - decoding one layer, cell by cell, into that layer's tables; one dispatch point for both formats
   * - ``hierarchy/edge_array``
     - the struct-of-arrays tables a read fills, per layer, constructed from the run's width
   * - ``hierarchy/registries``, ``hierarchy/hierarchy_ids``, ``hierarchy/hierarchy_reader_shared``
     - the ``(layer, datatype, type)`` to ``lay_id`` registry, the id types, the decoding of one OASIS cell's placements from the index
   * - ``hierarchy/placement_tree``
     - one tree per open layout, built once: levels, the settled top, the cells it reaches, each cell's flat count, a lazy walk over a cell's occurrences, and the flatten that writes a layer's flat projection; it views the placement rows and copies none, a lattice stays symbolic
   * - ``hierarchy/lift_walk``
     - the deep lift's compiled bookkeeping: the subtree-box fold and the descent that finds the intruders under a box (:doc:`hierarchy`)
   * - ``geometry/oasis_polygon_processor``, ``geometry/path_stroke``, ``geometry/types``
     - one layer bucket of a cell's local OASIS geometry; path to polygon conversion without an offsetting library
   * - ``common/types``, ``common/coord_width``, ``common/checked_math``
     - the integer ``Ring``/``Rings`` carriers and the arithmetic contract; the run-wide width and its promotion; the overflow-checked arithmetic
   * - ``common/settings``, ``common/log``, ``common/region_failure``
     - the mirrored run settings, the permanent run log on stderr, the exception channel out of an OpenMP region
   * - ``python/davinci/_core.pyx``
     - the binding: the ``Layout`` class the Python wrapper holds, the zero-copy column views, ``apply_settings``
   * - ``python/davinci/layout.py``, ``python/davinci/cells.py``
     - the user-facing :class:`davinci.Layout` and :class:`davinci.Cells`: the cell graph, the depths, the top-cell rule
   * - ``python/davinci/placement.py``
     - the Python face of the placement tree and its flatten, and the plan's host columns (``host_plan``) the C++ deep core reads
   * - ``python/davinci/arrays/``
     - the column blocks (:doc:`../api/arrays`): columns and nothing else, importing no NumPy

How it is tested
----------------

The correctness suite writes its own fixtures, so it needs no corpus:
``testing/unit/_gdsgen.py`` and ``_oasisgen.py`` are hand-written GDSII and
OASIS writers -- including the malformed cases -- and ``_layoutgen.py`` builds
every fixture layout at session start with the reference implementation, so a
disagreement about a well-formed file is the engine's. ``test_layout_malformed.py``
pins what each finding policy does; ``test_settings.py`` and
``test_settings_findings.py`` pin the settings surface; ``test_layer_forget.py``
pins the release rules; the reading group of ``testing/unit/README.md`` lists
the rest. A run leaves the working tree byte-for-byte unchanged.

.. seealso::

   :doc:`../guide/opening_layout` and :doc:`../guide/reading_layer`
      The same facts from the user's side.
   :doc:`../api/layout`
      Every attribute the compiled ``Layout`` exposes.
   :doc:`hierarchy`
      What the placement tables feed.
