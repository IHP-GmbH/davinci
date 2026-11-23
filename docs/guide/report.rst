.. _usage-12-writing-a-report:

Writing a report
================

Davinci writes KLayout-readable ``.lyrdb`` marker databases: one file per
run, one category per rule. A stored row, and a selection of stored rows,
is attributed to its own cell; a generated answer -- a merge, a boolean, a
sizing, every distance check's edge pairs -- is attributed to the top cell,
a deep one after projection through its placements. This page is the
mechanics of that file -- how a run declares it, how a
layer gets into it, what a marker can carry beside its geometry, what the
counters mean and when the file is closed. What to *put* into a report is the
subject of :doc:`checks` and :doc:`selecting_rows`; the compact command
table is :doc:`../commands/output`.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   import numpy as np
   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   nwell = layout.read_layer(31, 0)
   labels = layout.read_labels(63, 0)

Declare, write, save
--------------------

A run declares its report once, against the layout it was read from. Every
later output writes into that report, and ``save()`` closes it:

.. testcode::

   import davinci
   from davinci.report import report

   rep = report("example.lyrdb", layout, "metal1 rules")

   narrow = metal1.merged().width(0.23)
   print(narrow.output("M1.1", "min. metal1 width 0.23 um"))
   print(rep.add_output(metal1, "metal1", "every stored polygon on 8/0"))

.. testoutput::

   1
   5

Two spellings write the same thing. :meth:`~davinci.Layer.output` is the
receiver-first form the PDK decks write; :meth:`~davinci.Report.add_output`
is the report-first form the engine exposes. ``Layer.output`` resolves the
report declared last; ``rep.add_output`` writes to its explicit ``rep``
receiver. ``add_output`` returns the number of items written as an
``int``, and so does ``output``.

.. warning::

   **Import the factory as** ``from davinci.report import report``. The name
   ``davinci.report`` is both a function and a submodule: it is the compiled
   factory until something imports ``davinci.report``, after which it is the
   module. The compiled factory also refuses the :class:`davinci.Layout`
   wrapper, taking only the core object, and names its third parameter
   ``title`` where the Python factory names it ``description``. A report the
   compiled factory makes is **not declared**: ``output()`` cannot write into
   it, only its own ``add_output`` can. The explicit import is unambiguous,
   accepts either layout object and declares the report.

.. warning::

   **Declaring a report is a statement, not an argument.** ``output()`` is not
   handed a report; it writes into whichever one was declared last, which is
   why a deck never threads the report through its rules. With no report
   declared, ``output()`` raises ``RuntimeError: no report declared for this
   run -- call davinci.report(path, layout) before writing an output``.
   :func:`davinci.report.current` returns the declared report, or ``None``.

Every ``output`` creates a **category**: the first argument is the stable rule
identifier the reviewer filters on, the second the human-readable rule text
shown beside it.

A subset of a layer
-------------------

``rows=`` writes some of a layer's rows -- strictly ascending indices into its
arrays. A selection needs no ``rows``: a reference layer writes itself as a
subset of its owner. On a **deep edge layer** the chosen rows are taken
first and then projected through their placements, so each chosen row
becomes one marker per placement of its cell.

.. doctest::

   >>> rep.add_output(metal1, "two_rows", "rows 0 and 3 only", rows=np.array([0, 3]))
   2
   >>> metal1.with_area(100.0, None).output("M1.huge", "metal1 polygons over 100 um2")
   0

An empty selection still declares its category, with zero items, so an empty
result shows up as *clean* rather than vanishing from the file.

Text beside the geometry
------------------------

A ``.lyrdb`` item holds a list of values of which only the first has to be a
shape; KLayout's marker browser shows the text values stacked under the
marker. ``notes=`` writes them. For a one-row output -- a global density
marker -- the notes are the row's lines themselves:

.. doctest::

   >>> nwell.output("NW.global", "global nwell density", notes=[
   ...     "Global Density Violation", "ratio_percent     : 12.345"])
   1

``notes`` also takes, per row of the layer: ``None`` (no text), the name of a
**string** property column, a callable ``row -> sequence of str``, or one
sequence of lines per row. ``rows=`` subsets the notes as it subsets the
geometry, and a count that matches neither raises. The text is escaped exactly
as KLayout's own writer escapes it -- ``text: '...'`` with backslash and
quote escaped and control or non-ASCII bytes as octal -- so the file reads
back whole.

Left at its default, ``notes`` writes whatever the layer carries: the density
block below when its properties hold one, otherwise its properties as the
reference's tagged values -- ``[#name] float: ...`` or ``[#name] text: '...'``
per property, which is how an antenna marker's ratio reaches the browser --
otherwise nothing. Explicit notes on a **deep edge layer** or a
**deep-generated polygon layer** raise ``TypeError``: those rows become one
marker per placement, and a note cannot say which of them it belongs to.

A density result writes its block without being asked. Every window a
:meth:`~davinci.Layer.with_density` scan answers carries its measurements as
row properties (:doc:`density`), and ``output`` turns them into the eight
lines the reference deck writes:

.. testcode::

   windows = metal1.with_density(0.0, 0.2, davinci.tile_size(5.0))
   print(windows.output("M1.j", "min. metal1 density"))

.. testoutput::

   6

In the browser each such marker reads::

   Local Density Window Violation
   window_bbox_um    : (-1.000,1.500) - (4.000,6.500)
   window_area_um2   : 25.000
   layer_area_um2    : 4.000
   ratio_percent     : 16.000
   limit_percent     : 20.000 (min)
   gap_percent       : 4.000 (below limit)
   area_gap_um2      : 1.000

``notes=None`` writes the bare window instead, and ``notes=[...]`` replaces
the block. For a **global** density marker -- one row, scalars the deck
already holds -- :func:`davinci.writer.density_notes.global_density_notes`
builds the same eight lines:

.. doctest::

   >>> from davinci.writer.density_notes import global_density_notes
   >>> lines = global_density_notes((0.0, 0.0, 800.0, 800.0),
   ...                              chip_area=640000.0, layer_area=128000.0,
   ...                              ratio=0.2, limit=0.25, mode="min")
   >>> lines[0], lines[4], lines[6]
   ('Global Density Violation', 'ratio_percent     : 20.000', 'gap_percent       : 5.000 (below limit)')

Edges, and computed geometry
----------------------------

Every layer kind goes through the same entry point; the report reads
:attr:`~davinci.Layer.lay_type` off the layer and formats accordingly, so
an edge layer becomes ``edge:`` items and an edge-pair layer ``edge-pair:``
items. A generated layer -- the edges a :meth:`~davinci.Layer.to_edges`
returns, a boolean's result -- goes through the array path rather than
being registered as if it had been read from the file. Rows a deep command
generated in their cells' own frames are projected through their placements
first, so every marker lands where its cell is placed.

.. doctest::

   >>> rep.add_output(metal1.to_edges(), "edges", "directed polygon boundaries")
   52

Geometry you computed yourself, outside any layer, has its own entry points:
:meth:`~davinci.Report.add_output_arrays` for rings,
:meth:`~davinci.Report.add_output_edge_arrays` for edges and
:meth:`~davinci.Report.add_output_edge_pair_arrays` for edge pairs. The
ring form takes the ragged arrays and the cell each polygon belongs to:

.. code-block:: python

   rep.add_output_arrays("merged", "merged metal1",
                         cell_ids, ring_off, vert_off, xs, ys)

A layer's own ``output`` covers what the PDK decks write; the array form
exists for code that builds geometry without a layer.

A text layer has no place in a ``.lyrdb`` -- the format has no text item and
a label is not a shape -- so it refuses rather than inventing a box:

.. doctest::

   >>> labels.output("LBL", "every label")
   Traceback (most recent call last):
   TypeError: layer 63/0 is a text layer and cannot be written to a .lyrdb ...

Turn labels into markers first with :meth:`~davinci.Layer.texts` and
:data:`davinci.as_boxes` (see :doc:`labels`).

The counters, and closing the file
----------------------------------

The report keeps count as it goes. :attr:`~davinci.Report.item_count`,
:attr:`~davinci.Report.layer_count` and :attr:`~davinci.Report.saved` are
**attributes**, read without parentheses:

.. doctest::

   >>> rep.item_count, rep.layer_count, rep.saved
   (67, 7, False)
   >>> rep.save()
   67
   >>> rep.saved
   True

``save()`` returns the total item count, writes the header, one category per
output, the ``<cells>`` block with the ``<references>`` that make the report
hierarchical, and stitches the items in. The cells block cannot come earlier:
it is the union of every output's cells plus their parents, and that is not
known until the last layer has been added.

.. doctest::

   >>> with open("example.lyrdb", encoding="utf-8") as fh:
   ...     text = fh.read()
   >>> text.splitlines()[0]
   '<?xml version="1.0" encoding="utf-8"?>'
   >>> text.count("<category>'M1.1'</category>"), text.count("Local Density Window Violation")
   (1, 6)

A saved report is **closed**. Nothing more can be written into it, and a later
``output`` says so rather than silently appending:

.. doctest::

   >>> narrow.output("M1.1", "min. metal1 width 0.23 um")
   Traceback (most recent call last):
   RuntimeError: lyrdb: cannot add a layer after save() -- the report is closed

Declare a new report to keep writing; the new one becomes the current one.

``save(hierarchical=True)`` is the default and the one to use: the
``<references>`` block that places each cell comes straight from the
design's own placement tables. ``hierarchical=False`` writes the cells with
no placements -- what a report without a hierarchy to describe can honestly
claim. It is not a flattening, and it does not change the writer, which is
multi-threaded either way.

Items are written eagerly. ``add_output`` formats an output's items and
writes them to a side file immediately, keeping only counters and the list of
cells that contributed -- so peak memory is one layer, not the whole stack.

What the report checks for you
------------------------------

A report is **declared against a layout**, and adding a layer read from a
different one is refused with ``ValueError``: cell ids are indices into one particular open, and
they mean nothing in another. A layer must also still be **live** -- adding a
forgotten reference raises rather than quietly decoding a second time.

Writer threads
--------------

``report(path, layout, description=None, threads=0)`` takes a hard cap on
the writer's threads, not a fixed width. Zero, the default, caps at the CPUs
available to the process, bounded by the OpenMP runtime's own cap. The width
is chosen on the first whole read-layer output (regardless of its item
count), the first explicit selection or array output of more than 1,024
items, or the first read of ``threads`` or ``calibration``. Small whole
read-layer outputs can therefore trigger calibration too. On the first report
for a machine, build, runtime and destination device, the engine runs the real formatter at
several widths and a bounded write-plus-durability probe on the destination
filesystem, selects the smallest width within 5 % of the best predicted
end-to-end rate, and caches that choice in the system temporary directory
(``tempfile.gettempdir()``, a ``davinci-lyrdb-calibration-*.json`` file per
user and key). :attr:`~davinci.Report.threads` and
:attr:`~davinci.Report.calibration` expose the selected width and the
evidence:

.. doctest::

   >>> rep.threads > 0
   True
   >>> "threads" in rep.calibration and "storage" in rep.calibration
   True

Low free space skips the storage probe, and probe files are removed on
success and failure alike.

Reading a report back
---------------------

The package does not read ``.lyrdb`` files. To compare a report's geometry
with the design or with another tool's answer, turn it back into a layout
with the command-line tool ``davinci-lyrdb2layout`` (:doc:`../tools`), which
never holds either file whole.

.. seealso::

   :doc:`../commands/output`
      The command table: ``report``, ``output`` and ``save`` with every argument.
   :doc:`density`
      Where the density block's numbers come from.
   :doc:`../api/report`
      :class:`davinci.Report` and :func:`davinci.report.report` with every parameter.
   KLayout
      ``report(description, filename)`` in a KLayout DRC script and
      ``Region#output(category, description)`` are the counterparts of
      :func:`davinci.report.report` and :meth:`~davinci.Layer.output`. KLayout writes
      the whole database at the end of the script; Davinci serialises each
      output as it is added and closes the file on ``save()``.
