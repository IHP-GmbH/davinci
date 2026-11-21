.. _usage-3-reading-a-layer:

Reading a layer
===============

Opening a file eagerly probes its metadata and hierarchy but leaves geometry
encoded; reading a layer is eager too -- asking for it decodes that layer on
the spot. What comes back is the file's rows exactly as stored, in one ragged
vertex stream. This page covers what a read hands you, the one convention
behind the implicit edges, and the two things a read refuses to do: merge,
and happen twice.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   poly = layout.read_layer(30, 0)

A read is never merged
----------------------

The rows come back exactly as the file stores them: overlapping shapes stay
separate rows, and duplicates stay duplicates. Merging them is **your** call
-- :meth:`~davinci.Layer.merged`, see :doc:`hierarchical_merge` -- because a
read that merged would take the choice away, and every command downstream
assumes the caller made it deliberately.

.. note::

   This differs from KLayout, deliberately. Its ``input(l, d)`` hands back a
   region with merged semantics already applied and you need ``.raw`` to see
   the stored rows; :meth:`~davinci.Layout.read_layer` is always the stored
   rows.

What a read hands you
---------------------

.. doctest::

   >>> metal1 = layout.read_layer(8, 0)     # layer 8, datatype 0 -- AS STORED
   >>> metal1
   <davinci.Layer 8/0 polygon size=5 coord=int32>
   >>> metal1.size                          # polygons
   5
   >>> metal1.lay_type
   'polygon'
   >>> metal1.layer, metal1.datatype
   (8, 0)
   >>> metal1.coord_dtype                   # one integer width for the whole run
   dtype('int32')
   >>> metal1.valid                         # False once forgotten
   True

The geometry is one ragged stream of integer coordinates in database units,
cut into rings by ``sizes``:

.. doctest::

   >>> metal1.sizes                         # vertices per polygon -- and therefore edges
   array([ 4, 12, 10,  4,  4], dtype=uint32)
   >>> metal1.offsets                       # exclusive scan of sizes, total as its last row
   array([ 0,  4, 16, 26, 30, 34], dtype=int64)
   >>> metal1.x[:4], metal1.y[:4]           # the first ring's vertices
   (array([   0,    0, 1000, 1000], dtype=int32), array([   0, 1000, 1000,    0], dtype=int32))
   >>> metal1.vertices_of(0)                # (N, 2) -- the supported way to read one polygon
   array([[   0,    0],
          [   0, 1000],
          [1000, 1000],
          [1000,    0]], dtype=int32)

``x`` and ``y`` are NumPy views onto the engine's buffers -- no copy was made
-- and a ring closes implicitly: the last vertex connects back to the first,
so a polygon of *N* vertices has *N* edges. The coordinates are in the
polygon's **own cell's** frame: row 0 above is ``CHILD``'s square at the
origin, wherever ``CHILD`` is placed.

Edges: derived, or materialised
-------------------------------

A polygon's backing edges are **not** a table: storing them writes every
interior vertex twice and needs an owner column beside it -- 24 bytes per
edge against 8 per vertex -- so they are derived when asked for.

:meth:`~davinci.Layer.to_edges` is the materialising command, and it has
**merged semantics**: its edges are the boundaries of the receiver's *merged*
polygons, so a wall between two abutting or overlapping rows is not an edge
and a keyhole's cut line is dropped (``raw().to_edges()`` projects the drawn
rings without merging them). Its result is a registered **edge layer** that owns its
:class:`~davinci.EdgeArray`, carries the id of the polygon each edge came
from, and has a fresh identity, so a selection from it is an ``edge_ref``. The
edges are those of the layer's merged region in the top cell's frame:

.. doctest::

   >>> edges = metal1.to_edges()
   >>> edges
   <davinci.Layer 8/0 edge size=52 coord=int32>
   >>> int(metal1.sizes.sum()), edges.size
   (34, 52)
   >>> edges.edge_array.poly_id[:6]        # the edge's own row
   array([0, 1, 2, 3, 4, 5], dtype=int64)

Thirty-four stored vertices, fifty-two edges: the edges are the top cell's, where the child cell's four-edge square is placed six times
(32 + 5 x 4), and the donut's cut line (:doc:`column_blocks`) -- walked twice in
the stored outline, once in each direction, neither pass a boundary -- is left
out.

:meth:`~davinci.Layer.edges` is the transient, structural form -- the four
columns ``(x1, y1, x2, y2)``, one edge per vertex, built now rather than
stored and never merged -- and it answers in the **flat** frame: on a layer
whose rows sit in the top cell it is one edge per stored vertex, and on a
deep layer one edge per vertex of the flat projection (the stored rows
placed into the top cell):

.. doctest::

   >>> x1, y1, x2, y2 = poly.edges()          # poly lives in TOP only
   >>> len(x1)
   11
   >>> len(metal1.edges()[0])                 # TOP's 30 vertices + 6 placed 4-vertex squares
   54

**Row** ``j`` **ends at vertex** ``j``. That is the one implicit-edge
convention, so each ring's row 0 is its *closing* edge -- arriving at the
ring's first vertex from its last:

.. doctest::

   >>> poly.vertices_of(0)                   # a triangle
   array([[22000,     0],
          [22000,  1000],
          [23000,     0]], dtype=int32)
   >>> pe = poly.to_edges().edge_array
   >>> int(pe.x1[0]), int(pe.y1[0]), int(pe.x2[0]), int(pe.y2[0])
   (22000, 0, 22000, 1000)

``edges()`` and ``to_edges()`` are therefore different streams: ``edges()``
has one row per vertex, cut lines and interior walls included;
``to_edges()`` is the merged boundary. They agree only on rows that neither
overlap, abut nor carry a cut line. Both accept a polygon reference. The winding puts the
material to the **right** of every edge, which is what makes ``inside`` and
``outside`` meaningful for an edge (:ref:`syntax-6-edge-commands`).

A second read is refused
------------------------

.. doctest::

   >>> layout.read_layer(8, 0)
   Traceback (most recent call last):
   RuntimeError: layer 8/0 has already been read (5 polygons). ...

.. warning::

   Two handles onto one buffer is the shape of a use-after-free -- forgetting
   through either would invalidate both -- so the engine declines rather than
   handing out the second. Read each layer once and keep the handle. A deck's
   layer-definition module is where that read lives; a rule module receives
   the handle.

.. seealso::

   :doc:`column_blocks` -- the typed column arrays behind the stream, and how
   a hole is stored. :doc:`/api/arrays` -- every column of every block.
   :doc:`../commands/opening_layout` -- ``read_layer``, ``read_labels`` and
   the global transform. KLayout's ``input(l, d)`` is the counterpart of
   :meth:`~davinci.Layout.read_layer` with one difference that matters:
   KLayout's region is merged unless you ask for ``.raw``; this engine's read
   is raw unless you call :meth:`~davinci.Layer.merged`.
