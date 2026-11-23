.. _usage-13-writing-a-layout:

Writing a layout
================

Markers go into a report (:doc:`report`); geometry you want to keep as a
layout -- a derived layer, a fill pattern, a merged result -- goes through
the OASIS writer. It takes integer vertex columns straight off a layer and
writes them into one named cell.

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)

Writing layers as OASIS
-----------------------

:func:`davinci.writer.write_oasis` takes the destination, the cell
name, the grid steps per micron (``unit`` -- the layout's ``dbu``) and an
iterable of ``(layer, datatype, x, y,
sizes)`` tuples -- exactly the columns a layer hands out -- and returns the
number of polygons written:

.. testcode::

   from davinci.writer import write_oasis

   written = write_oasis("out.oas", "TOP", layout.dbu,
                         [(8, 0, metal1.x, metal1.y, metal1.sizes)])
   print(written)

.. testoutput::

   5

The vertices are integers at the run's width -- NumPy arrays, as the columns
above are.
``layers`` is consumed as a generator, so a caller can hand over one layer at
a time and release each after it is written instead of holding the whole set
resident. With the default ``threads=0``, the writer requests the OpenMP
runtime's current maximum. Each chunk is one encoding task. A small layer
that fits in one chunk gives one worker encoding work.

The writer writes **polygons only**: one cell, uncompressed, every record
self-contained, and no edges, edge pairs or labels. Turn an edge-pair layer
into polygons with :meth:`~davinci.Layer.polygons` first, and an edge layer
with :meth:`~davinci.Layer.extended` or one of its forms.

The result is an ordinary layout the reader opens like any other:

.. doctest::

   >>> back = davinci.Layout("out.oas")
   >>> back.top_cell, back.cell_count, back.dbu
   ('TOP', 1, 1000)
   >>> back.read_layer(8, 0).size
   5

.. warning::

   **The writer writes the rows you give it, in the frame they are in.** A
   layer read from a hierarchical design holds its rows in their own cells'
   coordinates -- the five rows above include ``CHILD``'s square at
   ``CHILD``'s origin, not at any of its six placements. To write what the
   design *covers*, hand the writer the flat projection:

   .. doctest::

      >>> flat = metal1.flatten()
      >>> write_oasis("flat.oas", "TOP", layout.dbu,
      ...             [(8, 0, flat.x, flat.y, flat.sizes)])
      10

   See :doc:`flattening` for what ``flatten()`` costs and when the engine
   would have done it anyway.

Turning a report back into a layout
-----------------------------------

To compare a report's markers *geometrically* -- against KLayout's answer, or
against the design they came from -- convert the report to a layout with the
command-line tool rather than in Python. It streams both files and never
holds either whole:

.. code-block:: bash

   davinci-lyrdb2layout --report out.lyrdb --layout design.gds --out markers.oas

The tool writes GDS or OASIS: ``--format gds|oasis`` picks one, and without it
the suffix of ``--out`` decides (``.oas`` or ``.oasis`` for OASIS, anything
else GDS). Every flag is documented in :doc:`../tools`.

.. seealso::

   :doc:`report`
      Markers, categories and notes go into a ``.lyrdb``, not a layout.
   :doc:`../tools`
      ``davinci-lyrdb2layout``, including reproducible output.
   KLayout
      ``Layout#write`` writes a whole hierarchical layout in either format;
      davinci's Python writer takes columns, writes OASIS only, and puts
      everything into a single cell.
