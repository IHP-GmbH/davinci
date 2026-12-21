.. _syntax-16-output:

Output
======

A run declares one report, every check writes its markers into it with
:meth:`~davinci.Layer.output`, and :meth:`~davinci.Report.save` closes the
KLayout-readable ``.lyrdb`` marker database. This page is the reference for
that path -- the declaration, the write, the text values a marker can carry,
and the save; :doc:`/guide/report` explains the writer's model and its
subset and array forms.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   import os
   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)

.. testcode::

   from davinci.report import report

   rep = report("run.lyrdb", layout, "the run's title")
   violations = metal1.merged().width(0.23)
   violations.output("M1.1", "Min metal1 width 0.23 um")
   rep.save()

.. testcleanup:: *

   for name in ("run.lyrdb", "example.lyrdb", "notes.lyrdb"):
       if os.path.exists(name):
           os.remove(name)

.. warning::

   **Import ``report`` from ``davinci.report``.** The attribute
   ``davinci.report`` is the compiled function ``(path, layout, title=None,
   threads=0)`` until something imports the submodule, after which it is the
   module -- and the compiled function takes only the core layout object,
   refusing a :class:`~davinci.Layout` wrapper.
   The explicit import is unambiguous and accepts either:

   .. doctest::

      >>> from davinci.report import report        # the one to write
      >>> type(davinci.report).__name__            # the attribute is now the module
      'module'
      >>> davinci.report("run.lyrdb", layout)
      Traceback (most recent call last):
      TypeError: 'module' object is not callable

The commands
------------

.. list-table::
   :header-rows: 1

   * - command
     - does
   * - ``davinci.report.report`` ``(path, layout, description=None, threads=0)``
     - Declare the run's report against a layout. (The compiled
       :func:`davinci._core.report` function spells the third argument ``title``.)
   * - :meth:`Layer.output(category=None, description=None, rows=None, notes=...) <davinci.Layer.output>`
     - Write this layer into the **currently declared** report. Returns the
       item count.
   * - :meth:`Report.save(hierarchical=True) <davinci.Report.save>`
     - Write the report and close it. Returns the total item count.
   * - :attr:`~davinci.Report.item_count` · :attr:`~davinci.Report.layer_count` · :attr:`~davinci.Report.saved`
     - Items and categories written so far, and whether ``save`` has run.
       **Attributes**, no parentheses.
   * - :attr:`~davinci.Report.threads` · :attr:`~davinci.Report.calibration` ·
       :attr:`~davinci.Report.layout`
     - The writer width chosen for this machine, the evidence behind it, and
       the core layout the report describes.
   * - :meth:`~davinci.Report.add_output` ·
       :meth:`~davinci.Report.add_output_arrays` ·
       :meth:`~davinci.Report.add_output_edge_arrays` ·
       :meth:`~davinci.Report.add_output_edge_pair_arrays`
     - The report-first writers ``output`` is bound to, and their array forms
       for columns built outside a layer.

.. warning::

   **Declaring a report is a statement, not an argument.** A later ``output``
   writes into whichever report was declared last, which is why it is not
   threaded through every check -- and ``output`` raises if no report has been
   declared. Save once: a second ``save()`` on the same report raises.

.. doctest::

   >>> rep = report("example.lyrdb", layout, "metal1 rules")
   >>> narrow = metal1.merged().width(0.23)
   >>> narrow.output("M1.1", "Min metal1 width 0.23 um")     # the item count
   1
   >>> rep.item_count, rep.layer_count, rep.saved
   (1, 1, False)
   >>> rep.save()                                             # the total item count
   1
   >>> rep.saved
   True
   >>> rep.save()
   Traceback (most recent call last):
   RuntimeError: lyrdb: save() called twice on example.lyrdb
   >>> with open("example.lyrdb") as fh:
   ...     print(fh.readline().strip())
   <?xml version="1.0" encoding="utf-8"?>

Text beside the geometry
------------------------

**``notes=`` writes text values beside the geometry.** A ``.lyrdb`` item holds
a list of values and only the first has to be a shape; KLayout's marker browser
shows the text values stacked under the marker. ``notes`` takes, per row of the
layer: ``None`` (no text -- also how a deck suppresses the block a density
result carries by default), the name of a **string** property column, one
sequence of str per row, or -- for a one-row output such as a global density
marker -- the row's lines themselves. A callable is refused. ``rows=`` subsets
the notes as it subsets the geometry, and a count that matches neither raises.

**``notes_format=`` writes a line per marker from the row's own values**,
instead of ``notes=``, filled in C++. It is a printf-style line whose every
placeholder names its value, ``%(name)<flags><width>.<precision><conversion>``:
flags ``-+ #0``; ``d`` and ``i`` write a number's integer part, ``f F e E g G``
a number, ``s`` text; ``%%`` is a percent sign. A name is a property column of
the layer, else ``row`` (the row's position in the layer), else a measure of
the row in microns: ``left``, ``bottom``, ``right``, ``top`` on every kind,
``area`` (um^2) on polygons, ``length`` on edges, ``distance`` on edge pairs
(the shortest distance between the two edges, 0 where they touch). A row whose
named property is absent gets no line. An unknown name, or a conversion that
does not fit its value, raises before anything is written and names the
placeholder:
``width.output("M1.1", "min width", notes_format="width %(distance).3f um at (%(left).3f, %(bottom).3f)")``. The text is escaped exactly as KLayout's own writer
escapes it (``text: '...'``, backslash and quote escaped, control and
non-ASCII bytes as octal), so the file reads back whole.

A density window writes its eight lines without being asked (:doc:`density`);
``notes=None`` writes the bare window, and a list of lines per row replaces the
block:

.. testcode::

   rep = report("notes.lyrdb", layout, "density and notes")
   thin = metal1.with_density(0.0, 0.2, davinci.tile_size(5.0))
   print(thin.output("M1.j", "min. metal1 density"))             # eight lines per window
   print(thin.output("M1.j-bare", "the same windows", notes=None))
   print(metal1.merged().width(0.23).output(
       "M1.1", "min width", notes=[["neck", "0.1 um wide"]]))    # one row, its two lines
   rep.save()
   with open("notes.lyrdb") as fh:
       texts = [line.strip() for line in fh if "text:" in line]
   print(len(texts))
   for line in texts[:8]:
       print(line)
   print(texts[-1])

.. testoutput::

   6
   6
   1
   49
   <value>text: 'Local Density Window Violation'</value>
   <value>text: 'window_bbox_um    : (-1.000,1.500) - (4.000,6.500)'</value>
   <value>text: 'window_area_um2   : 25.000'</value>
   <value>text: 'layer_area_um2    : 4.000'</value>
   <value>text: 'ratio_percent     : 16.000'</value>
   <value>text: 'limit_percent     : 20.000 (min)'</value>
   <value>text: 'gap_percent       : 4.000 (below limit)'</value>
   <value>text: 'area_gap_um2      : 1.000'</value>
   ...<value>text: 'neck'</value><value>text: '0.1 um wide'</value>...

For a global density marker,
``davinci.writer.density_notes.global_density_notes(bbox, chip_area,
layer_area, ratio, limit, mode)`` builds the eight lines from the scalars a
deck already has.

Saving
------

``save(hierarchical=True)`` is the default and the one to use: it includes the
design's placement references in the report; ``False`` writes the cells without
them (it does not flatten the report); both use the same native writer. The result is a
KLayout-readable ``.lyrdb`` marker database in which a :term:`deep` answer is
stored once and expanded through its placements as it is written.

A polygon with holes is written as one ring, each hole joined to the outer
boundary by a keyhole cut (the demo's donut is written that way). Each cut
ends on a vertex, exactly on an edge, or at an end of the sloped edge it
meets, so no cut is rounded onto a sloped edge and the written shape is the
merged shape exactly. Which vertex a written polygon starts from is not part
of the format's contract: compare reports geometrically, not as text.

The ``davinci-lyrdb2layout`` tool converts a report back to GDS or OASIS, which
is how the output gets compared *geometrically* -- against KLayout, or against
the design it came from. See :doc:`/tools`.

.. seealso::

   KLayout DRC: ``DRC#report`` and ``Region#output`` (``Layer#output``), with
   the same category-and-description arguments; ``DRC#threads`` is the
   ``threads`` argument of ``report`` here. Difference: the report is declared
   against a layout, and a layer from another layout is refused.

   :doc:`/guide/report` -- subsets, arrays, the writer's calibration;
   :doc:`density` -- the block a density marker carries; :doc:`/api/report`
   -- every method and attribute of :class:`~davinci.Report`; :doc:`/tools`
   -- ``davinci-lyrdb2layout``.
