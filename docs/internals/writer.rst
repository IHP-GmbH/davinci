The writer
==========

Davinci writes three things: KLayout-compatible ``.lyrdb`` marker databases
(the run's report), OASIS layouts from polygon columns, and -- through
``davinci-lyrdb2layout`` -- GDS or OASIS layouts rebuilt from a report. All
three are C++ with a thin Python face, all three stream rather than hold, and
all three are serialization boundaries: they must write exactly what the
engine computed, in the order it computed it, and never repair geometry on the
way out. This page is what a contributor touching output must know.

.. contents:: On this page
   :local:
   :depth: 1

The report
----------

One ``.lyrdb`` for a whole run, built a layer at a time. ``report`` imported
with ``from davinci.report import report`` declares it against a layout; :meth:`davinci.Layer.output` and
:meth:`davinci.Report.add_output` write outputs into it;
:meth:`davinci.Report.save` closes it. The writer is ``src/core/io/lyrdb_dump.cpp``
behind the ``Report`` class of ``_core.pyx``; the Python declaration
factory (``report.py``) constructs and returns that compiled class.
Three design decisions shape everything
in it:

- **There is one entry point for every kind.** The caller does not choose a
  writer; it hands over an output and the writer formats whatever that output
  turned out to be -- polygons, edges or edge pairs, mirroring
  :attr:`davinci.Layer.lay_type` exactly, which is where the value comes from.
  A text layer is refused when it arrives: the format has no text item.
- **Outputs are serialised eagerly.** ``add_output`` formats the items and
  writes them to a side file immediately, keeping only counters and the list
  of cells that contributed, so the layer can be released the moment it has
  been added and peak memory is one layer rather than the whole stack.
- **The cells block comes last.** ``save()`` writes the header, one category
  per output, the ``<cells>`` block with the ``<references>`` that make the
  report hierarchical, and stitches the items in. The cells block cannot come
  earlier: it is the union of every output's cells plus the transitive closure
  of their parents, and that is not known until the last output.

A report is declared against a layout, and every later call reads the layout
off the report; an output from a different layout is refused, because cell
ids are indices into one particular open. A deep result is written compact --
markers in their cells' frames -- and appears at every placement in the viewer
through the references. The writer uses the cell attribution of a native
answer. Supported transforms can retain the source cells. Projected geometry
is written in the selected top cell's frame (:doc:`cpp_route`).

**Values beside the geometry.** An item holds a list of values and only the
first has to be a shape. ``notes=`` on an output writes text values after it
-- what a density window measured, an antenna ratio -- and KLayout's marker
browser shows them stacked under the marker. ``python/davinci/writer/notes.py``
resolves the argument on the host, once, at output (a callable is refused:
no note is made by Python code per row); ``notes_format=``, a printf-style line
naming the row's values, is parsed and filled in C++
(``src/kernel/port/report/note_format.cpp``); ``density_notes.py``
writes the reference deck's eight lines from the exact integers a density
scan attached to its rows; the C++ side takes the notes flattened into three
arrays (the bytes, the note offsets, the item offsets) plus one kind byte per
note saying whether it is escaped text or a verbatim tagged value such as the
reference's ``[#ratio] float: 34``.

**The writer's width is calibrated, not fixed.** ``threads`` on
:func:`davinci.report.report` is a cap; ``python/davinci/writer/lyrdb_calibration.py``
measures the native formatter at candidate OpenMP widths and the destination's
durability separately, picks the smallest width within five percent of the
best predicted end-to-end rate, and caches the decision per machine, build,
runtime and destination device. :attr:`davinci.Report.threads` and
:attr:`davinci.Report.calibration` expose the choice and its evidence.

.. testcode::

   from davinci.report import report

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0).merged()
   rep = report("internals.lyrdb", layout, "writer example")
   print(metal1.width(0.23).output("M1.1", "min width"))
   print(rep.item_count, rep.layer_count, rep.saved)
   print(rep.save(), rep.saved)
   with open("internals.lyrdb", encoding="utf-8") as fh:
       print(fh.readline().strip())

.. testoutput::

   1
   1 1 False
   1 True
   <?xml version="1.0" encoding="utf-8"?>

Layout writers
--------------

``write_oasis`` (``python/davinci/writer/oasis.py`` over
``src/core/io/oasis_writer.cpp``) is a generic OASIS (SEMI P39) polygon writer: one
top cell, any number of polygon layers, rings of any vertex count --
OASIS has no 8,190-point cap, which is exactly why the engine's flat dumps are
OASIS and not GDS. It is uncompressed, every record self-contained, and
multi-threaded with bulk writes: OpenMP encodes fixed-size polygon chunks
concurrently and an ordered section streams them to disk in order. Coordinates
pass through at the run width, int32 or int64, with no widening copy; the
Python face only normalises the inputs (NumPy arrays) into the contiguous
columns the C++ writer takes. See
:doc:`../guide/writing_layout`.

``src/core/io/gds_writer.cpp`` is a streaming, record-at-a-time GDSII writer that
holds no layout: a cell is opened, its shapes and instances are written, and
it is closed. It exists because converting a report through a general-purpose
layout library builds an in-memory object per shape, so the memory grows with
the report, and it is what ``davinci-lyrdb2layout`` writes GDS with. The ``.lyrdb`` **probe** (``src/core/io/lyrdb_probe.cpp``) is its
reading half: the report is streamed through a fixed window and what survives
is a span per marker -- offset, length, cell, category, about 20 bytes -- so
the converter never maps the file. Only geometry values become spans; text and
float values are counted and passed over. The program itself is
:doc:`../tools`.

The invariants
--------------

.. warning::

   Output code is a serialization boundary, not a geometry repair stage. It
   must preserve integer coordinates at the run's width, marker order (the
   report's category order is the order of the ``output`` calls, and
   comparisons downstream depend on it), category names and descriptions,
   and every attached value byte for byte. A change that "cleans up" geometry on
   the way out changes the answer.

- **Bytes do not depend on the thread count.** The ordered splice makes a
  worker's output independent of which worker produced it, and the tests pin
  that one job and many agree byte for byte. The only thing that may differ
  between two runs is a GDS header timestamp, which ``SOURCE_DATE_EPOCH`` pins.
- **Only output goes to disk.** Intermediate geometry stays in memory, where
  ownership and lifetime are visible to the engine; the report's side files
  are the one exception, and ``save()`` folds them in.
- **A hole is written as a keyhole, and no cut bends an edge.** The engine's ring stream holds one ring per polygon, as
  GDS and OASIS do (neither has a hole record), so a merged polygon with holes
  leaves the geometry core as one ring, each hole joined to the outline by a
  horizontal cut from its leftmost vertex
  (``src/kernel/bridge/keyhole.hpp``, ``rings.cpp``). A polygon with only
  horizontal, vertical and 45-degree edges keeps those row cuts, which land on
  grid points. A polygon with a hole and an edge at any other angle is joined
  by cuts that end on a vertex, exactly on an edge, or at an end of the
  sloped edge they meet (``ring_stream`` with ``vertex_cuts``), so no landing
  is rounded and the ring, merged again, is the merged polygon exactly.
  ``Region.rings`` and ``Region.vertex_keyhole_rings`` write the same rings;
  the second takes a work bound and returns ``None`` past it, and the
  hierarchical context pass, which reads it, then sends the check to the flat
  route (:doc:`hierarchy`).
- **Escaping is the reference's.** Text values are escaped exactly as
  KLayout's own writer escapes them -- ``text: '...'``, backslash and quote
  escaped, control and non-ASCII bytes as octal -- so the file reads back
  whole in KLayout.

The files
---------

.. list-table::
   :header-rows: 1

   * - file
     - holds
   * - ``src/core/io/lyrdb_dump.cpp``, ``src/core/io/lyrdb_dump.hpp``
     - the ``.lyrdb`` writer: one entry point per output, the item formatter, the notes arrays, the synthetic probe stream the calibration drives
   * - ``python/davinci/_core.pyx`` (``Report``, ``report``)
     - the binding: category and kind detection off the layer, the deep and generated report sources, the notes packing
   * - ``python/davinci/report.py``
     - the declared report: ``report()`` and ``current()``; why the factory is reached through ``_core``
   * - ``python/davinci/writer/notes.py``, ``density_notes.py``
     - the ``notes=`` argument and the density block's eight lines
   * - ``src/kernel/port/report/note_format.cpp``
     - ``notes_format=``: the line's parse, the row measures and the fill
   * - ``python/davinci/writer/lyrdb_calibration.py``
     - the Python face of the formatter and storage probes, the width selection and the cache; since 1.4.0 each step runs in ``davinci._kernel``
   * - ``python/davinci/writer/oasis.py``, ``src/core/io/oasis_writer.cpp``
     - the OASIS writer and its Python face
   * - ``src/core/io/gds_writer.cpp``, ``src/core/io/lyrdb_probe.cpp``, ``src/tools/lyrdb_to_layout_main.cpp``
     - the streaming GDS writer, the report probe, and the converter that uses both

How it is tested
----------------

``testing/unit/test_report.py`` and ``test_report_reference.py`` parse the
written file through an independent reader and assert geometry as well as
counts -- an equality between two empty outputs is a vacuous pass, so the
counts are pinned too; ``test_deep_report.py`` pins that a deep result is
written compact and expands through its references; ``test_writer.py`` pins
``write_oasis``; ``test_lyrdb_calibration.py`` pins the width selection;
``test_cmd_density.py`` pins the eight text lines. ``testing/tools/`` runs the
installed ``davinci-lyrdb2layout`` against reports the suite writes -- the
round trip, the fracturing, the timestamp pin, every refused option -- and
builds nothing.

.. seealso::

   :doc:`../guide/report` and :doc:`../commands/output`
      The user's side of the report: categories, ``notes=``, ``save()``.
   :doc:`../api/report`
      :class:`davinci.Report` and :func:`davinci.report.report`, from the docstrings.
   :doc:`../tools`
      ``davinci-lyrdb2layout``, with a runnable round trip.
