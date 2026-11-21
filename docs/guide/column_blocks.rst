.. _usage-4-the-column-blocks:

The column blocks
=================

Behind every layer is a typed block of columns sharing one row index -- a
:class:`~davinci.PolygonArray` for rings, an :class:`~davinci.EdgeArray` for
segments, an :class:`~davinci.EdgePairArray` for check markers, a
:class:`~davinci.TextArray` for labels. This page shows what each block
holds, and the one convention every reader of a polygon block needs: how a
hole is stored.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   labels = layout.read_labels(63, 0)

The polygon block
-----------------

.. doctest::

   >>> pa = metal1.polygon_array
   >>> pa
   <PolygonArray polygons=5 derived=pending with_holes=->
   >>> pa.cell_trans_id             # the owning cell-transform variant, per polygon
   array([1, 0, 0, 0, 0], dtype=uint32)
   >>> pa.vertex_count              # vertices in this ring
   array([ 4, 12, 10,  4,  4], dtype=uint32)
   >>> pa.ortho                     # is every edge axis-aligned
   array([ True,  True,  True,  True,  True])
   >>> pa.ring                      # does this outline enclose a hole
   array([False, False,  True, False, False])

``ortho`` and ``ring`` are derived once per layer, the first time either is
read, because many checks want them and recomputing either is a vertex pass
each time -- and a layer nobody asks never pays that pass. Until then the
block's repr shows ``derived=pending``. They are NumPy arrays like the other
columns.
``cell_trans_id`` is the row's link into the hierarchy: row 0 belongs to
variant 1 (``CHILD`` under its one transform), the other four to variant 0
(``TOP``). The ids index the per-variant tables of :doc:`opening_layout` and
the bounding-box arrays of :doc:`whole_layer_answers`.

How a hole is stored
--------------------

**Neither format has a hole record.** A polygon with one arrives as a single
closed outline with a *cut line* stitched from the outer boundary to the
inner, so the loop visits one vertex twice. Row 2 of the demonstration metal
is a 2 x 2 um plate with a 1 x 1 um hole:

.. doctest::

   >>> metal1.vertices_of(2)
   array([[16000, -3000],
          [16000, -1500],
          [16500, -1500],
          [16500, -2500],
          [17500, -2500],
          [17500, -1500],
          [16000, -1500],
          [16000, -1000],
          [18000, -1000],
          [18000, -3000]], dtype=int32)

Ten vertices for what a human would draw as two four-vertex rings: the
outline runs up the left side to ``(16000, -1500)``, cuts in to the hole,
walks the hole, comes back out along the same cut to ``(16000, -1500)`` --
the repeated vertex -- and finishes the outer boundary. That repeated vertex
is the only marker there is, and ``ring`` is what reports it. Nothing is
removed or reordered; the cut stays exactly where the file put it.

.. note::

   Because the hole is a cut, ``with_holes()`` on anything read from a file
   counts what ``ring`` counts, and a generated ring (a merge, a boolean, a
   sizing) writes its holes the same way -- so a result can be an operand
   (:doc:`building_geometry`). A generated cut is not rounded onto a sloped
   edge: it ends on a vertex, at a grid point exactly on an edge, or at an
   end of the sloped edge it meets, so the written ring covers exactly the
   merged shape. The two feet of the cut line are the one pair
   of collinear vertices a generating command keeps, because a keyhole ring
   needs them to be read back into its rings.

The other blocks
----------------

A reader only ever makes rings, so the other kinds come from operations: an
edge layer from :meth:`~davinci.Layer.to_edges` or an edge command, an
edge-pair layer from a distance check, a text layer from
:meth:`~davinci.Layout.read_labels`.

.. doctest::

   >>> ea = metal1.to_edges().edge_array
   >>> ea
   <EdgeArray edges=52 coord=int32>
   >>> ea.poly_id[:4], ea.x1[:4]
   (array([0, 1, 2, 3], dtype=int64), array([14000, 14000, 15000, 15000], dtype=int32))

An :class:`~davinci.EdgeArray` holds ``x1, y1, x2, y2`` per edge and
``poly_id``. An edge layer the C++ route builds (see
:doc:`../internals/cpp_route`) -- which is what printed the 52 edges above, the
top cell's, with the child square counted once per placement -- numbers its own
rows there in ``poly_id``. An
:class:`~davinci.EdgePairArray` holds the two edges of a marker as ``a_*``
and ``b_*`` plus a ``symmetric`` flag, set for the single-layer checks where
the two edges play the same role:

.. doctest::

   >>> epa = metal1.merged().width(0.23).edge_pair_array
   >>> epa
   <EdgePairArray pairs=1 coord=int32>
   >>> int(epa.a_y1[0]), int(epa.b_y1[0]), bool(epa.symmetric[0])
   (-2450, -2550, True)

The two edges of the one width marker are 100 dbu apart -- the neck the check
found. A :class:`~davinci.TextArray` holds the strings, their anchors and
``cell_trans_id``, the owning variant per label. The anchors are views like
every coordinate column; the strings live in a C++ container, so ``text``
builds a Python list the first time it is read and keeps it:

.. doctest::

   >>> ta = labels.text_array
   >>> ta
   <TextArray texts=3 coord=int32>
   >>> ta.text, ta.x, ta.y
   (['VDD', 'VSS', 'net1'], array([ 5000,  5000, 20500], dtype=int32), array([-2500, -1400,   500], dtype=int32))

Every block has ``size`` and shares the row index of the layer that owns it,
so a selection's rows index straight into these columns.

.. seealso::

   :doc:`/api/arrays` -- every column of every block, from the docstrings.
   :doc:`reading_layer` -- the ragged stream the polygon block sits over.
   :doc:`edges_and_edge_pairs` -- what an edge layer and an edge-pair layer
   are for. KLayout keeps a ``Polygon`` object per shape with explicit hole
   contours; this engine keeps columns, and the hole is the cut line the
   file formats themselves use.
