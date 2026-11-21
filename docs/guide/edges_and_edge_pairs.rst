Edges and edge pairs
====================

An edge layer stores directed segments. It can come from polygon boundaries,
from the first or second side of a check marker, or from a selector that clips
an existing edge stream. Edge selectors can filter by direction and length or
cut segments at a region boundary. This page answers how an edge-pair finding
turns back into polygons or either of its edges; the detailed command tables
are :doc:`../commands/edges` and :doc:`../commands/edge_pairs`.

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)

An edge-pair layer stores two facing edges per row. Width, spacing,
separation, overlap, and enclosure checks return this type. Every pair sits
in the top cell's frame -- its two edges may come from different polygons,
so there is no cell to look through -- and the report attributes it there.
A single-layer check (``width``, ``space``, ``notch``, ``isolated``) marks
its pairs ``symmetric``: the two edges play the same role. Convert a pair
layer explicitly when a later operation needs polygons or individual edges:

.. doctest::

   >>> pairs = metal1.merged().width(0.23)
   >>> pairs.size, pairs.lay_type
   (1, 'edge_pair')
   >>> pairs.polygons(0.001).size
   1
   >>> pairs.first_edges().size, pairs.second_edges().size, pairs.to_edges().size
   (1, 1, 2)

The enlargement passed to ``polygons`` keeps zero-width markers visible.
Pair-distance, internal-angle, and edge-length windows --
:meth:`~davinci.Layer.with_distance`, :meth:`~davinci.Layer.with_internal_angle`
and :meth:`~davinci.Layer.with_length`, each with its ``without_*``
complement -- select rows without changing the pair geometry; on a pair
layer ``with_length(..., davinci.both)`` keeps a pair only when both of its
edges pass. See :doc:`checks` for exact distance semantics
and :doc:`../commands/index` for full family navigation and signatures.

.. seealso::

   KLayout's counterparts are ``Edges`` and ``EdgePairs``, with
   ``EdgePairs#polygons``, ``#first_edges`` and ``#second_edges`` providing
   the same conversions. :doc:`checks` explains how the pairs are produced;
   :doc:`../commands/edges` and :doc:`../commands/edge_pairs` list every
   selector and builder.
