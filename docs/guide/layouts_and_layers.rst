Layouts and layers
==================

A deck holds two kinds of object. A :class:`davinci.Layout` is one opened
design with its hierarchy settled; a :class:`davinci.Layer` is one typed
collection of geometry -- read from the design, or produced by a command --
and every command is a method of it. This page is the map of the two before
the next chapters go into each.

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   poly = layout.read_layer(30, 0)
   labels = layout.read_labels(63, 0)

The layout
----------

Opening a file settles the top cell, retains hierarchy edges and computes
hierarchy depth. The native CSR ``cell_graph`` is built on first access.
The open does not materialize layer geometry, although the GDS probe inspects
coordinates for statistics. A layer is decoded when you ask for it, by its
layer and datatype numbers, and labels are a separate read of their own:

.. testcode::

   layout = davinci.Layout("demo.oas", top_cell="TOP")
   metal1_oas = layout.read_layer(8, 0)
   labels_oas = layout.read_labels(63, 0)
   print(layout.top_cell, metal1_oas.size, labels_oas.size)

.. testoutput::

   TOP 5 3

Geometry on 63/0 and labels on 63/0 are two different layers with two sets of
tables; forgetting one leaves the other alone. :doc:`opening_layout` covers
the top-cell rule, format detection and the placement tables.

.. warning::

   **Each layer/datatype pair is read once per layout.** A second
   ``read_layer(8, 0)`` raises instead of handing out a second handle onto the
   same arrays, because two handles onto one buffer is the shape of a
   use-after-free. Read once and pass the handle around -- a deck's
   layer-definition module exists for exactly this.

Four kinds of layer
-------------------

Every layer has a kind, and a command accepts some kinds and refuses the
others:

.. list-table::
   :header-rows: 1

   * - ``lay_type``
     - holds
     - comes from
   * - ``polygon``
     - closed rings; a hole is a cut line to the outer boundary
     - :meth:`~davinci.Layout.read_layer`, the booleans, :meth:`~davinci.Layer.sized`, …
   * - ``edge``
     - directed segments
     - :meth:`~davinci.Layer.to_edges`, :meth:`~davinci.Layer.first_edges`, :meth:`~davinci.Layer.centers`, …
   * - ``edge_pair``
     - two facing edges and the space between them
     - every distance check
   * - ``text``
     - a string at a point
     - :meth:`~davinci.Layout.read_labels`

A **selection** -- anything that keeps some rows of a layer -- is a reference
onto its owner, ``polygon_ref`` or ``edge_ref``: it names rows and copies no
coordinate, and it is an ordinary layer everywhere else. ``select`` names the
rows you give it; a filter or a relation reads its receiver **merged**
(merged semantics, :doc:`flattening`), so the rows it names are those of the
receiver's merged view unless the receiver is ``raw()``. A read returns a
polygon or text layer; a reader only ever makes rings.

.. doctest::

   >>> metal1.lay_type, labels.lay_type
   ('polygon', 'text')
   >>> metal1.to_edges().lay_type, metal1.merged().width(0.23).lay_type
   ('edge', 'edge_pair')
   >>> some = metal1.select([0, 2])                 # a selection by row
   >>> some.lay_type, some.is_ref, some.x is metal1.x
   ('polygon_ref', True, True)
   >>> metal1.with_area(0.0, 2.0).lay_type          # every row filter answers one too
   'polygon_ref'

Layers compose
--------------

A command returns a layer, and that layer is a valid receiver for the next
command. A boolean, a sizing or a selection never changes its operands' rows;
the one command that writes into its receiver is
:meth:`~davinci.Layer.evaluate`, which annotates the rows with user
properties in place (:doc:`properties`).

.. doctest::

   >>> on_metal = poly & metal1                     # the intersection, a new layer
   >>> clear = poly - metal1
   >>> on_metal.size, clear.size, poly.size         # poly is untouched
   (2, 5, 3)
   >>> (poly & metal1).merged().width(0.5).size     # a check on a derived layer
   2

The four kinds and the reference layers are the whole type system. There is
no result object to unwrap and no second API for a hierarchical design: the
same calls run on the demonstration layout's two cells as would run on a flat
one, and only what the numbers mean changes (:doc:`mental_model`).

.. seealso::

   :doc:`reading_layer` -- what a read hands back and the ragged vertex
   stream. :doc:`column_blocks` -- the typed column arrays behind each kind.
   :doc:`../commands/how_to_read` -- the property-versus-call rule and the
   window conventions. In KLayout, ``input(l, d)`` returns a ``Region`` whose
   shapes already carry merged semantics; ``read_layer`` returns the stored
   rows, and merging is a call (:doc:`hierarchical_merge`).
