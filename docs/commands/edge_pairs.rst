.. _syntax-7-edge-pair-commands:

Edge-pair commands
==================

A distance check returns an **edge-pair** layer: one row per violation, holding
the two facing edges and the space between them (an ``==`` / ``!=`` expression
and the polygon validity check answer other kinds: :doc:`checks`). These commands read that
layer -- turn the pairs into polygons the report and the booleans understand,
pull out the first or the second edge of every pair, or keep the pairs whose
distance, angle or edge length falls in a window.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   via = layout.read_layer(19, 0)
   narrow = metal1.merged().width(0.23)
   enclosure = metal1.merged().enclosing(via.merged(), 0.1)

The commands
------------

.. list-table::
   :header-rows: 1

   * - command
     - answers
   * - :meth:`polygons(e=0) <davinci.Layer.polygons>`
     - Each pair as the polygon between its two edges, enlarged by ``e``.
   * - :meth:`first_edges() <davinci.Layer.first_edges>`
     - The first edge of every pair, as an edge layer.
   * - :meth:`second_edges() <davinci.Layer.second_edges>`
     - The second edge of every pair.
   * - :meth:`to_edges() <davinci.Layer.to_edges>`
     - Both edges of every pair as one edge layer, the first then the second,
       pair by pair: the reference's ``edges`` on an edge-pair collection, the
       order-free spelling of a pair.
   * - :meth:`with_distance <davinci.Layer.with_distance>` / :meth:`without_distance <davinci.Layer.without_distance>`
     - The pairs whose edge-to-edge distance is in a window.
   * - :meth:`with_internal_angle <davinci.Layer.with_internal_angle>` / :meth:`without_internal_angle <davinci.Layer.without_internal_angle>`
     - The pairs whose edges enclose an angle in a window.
   * - :meth:`with_length(*bounds, both=False) <davinci.Layer.with_length>`
     - The pairs whose length falls in a window; ``both=True`` requires both
       edges to qualify.
   * - :meth:`is_edge_pairs() <davinci.Layer.is_edge_pairs>`
     - Whether this layer holds edge-pair rows.

The fixture's metal has one width violation -- a 0.1 µm bridge, 1 µm long --
and its child cell's badly enclosed via appears six times:

.. doctest::

   >>> narrow.size, narrow.lay_type
   (1, 'edge_pair')
   >>> narrow.is_edge_pairs(), metal1.is_edge_pairs()
   (True, False)
   >>> enclosure.size
   6

From pairs to polygons and edges
--------------------------------

.. doctest::

   >>> markers = narrow.polygons()
   >>> markers.size, markers.lay_type
   (1, 'polygon')
   >>> str(markers.area())                 # 1 um by 0.1 um
   '0.1'
   >>> str(narrow.polygons(0.001).area())   # enlarged by 1 nm all round
   '0.102204'
   >>> narrow.first_edges().size, narrow.second_edges().size
   (1, 1)
   >>> narrow.to_edges().size               # both edges, as one edge layer
   2

.. warning::

   **polygons() discards a zero-width answer.** A zero enclosure is a real edge
   pair of zero area, so ``.polygons()`` drops it while the pair itself is
   there -- which is why a deck writes ``.polygons(0.001)`` where a zero
   enclosure must still show. When a rule asks whether a check found *anything*, test the
   edge-pair layer -- its :attr:`~davinci.Layer.size`,
   :meth:`~davinci.Layer.count` or :meth:`~davinci.Layer.first_edges` -- rather
   than its polygons.

.. note::

   ``.polygons()`` also **merges touching markers** where the reference keeps
   them separate. On a 1 µm square enclosing a via 0.05 µm in from each side,
   ``enclosing(via, 0.1)`` gives four pairs on both engines; ``.polygons()``
   gives 1 polygon here and 4 in KLayout 0.30.9, at **identical area**, and
   KLayout's own ``.merged()`` collapses its 4 to this engine's 1. A
   comparison by marker *count* can therefore read as a mismatch on a rule
   whose area is right; compare the covered area instead.

Filtering pairs
---------------

A pair's distance is the rounded integer distance the check measured, in
database units, tested against a window in microns. The via's enclosure is
0.05 µm on its short side:

.. doctest::

   >>> narrow.with_distance(0.0, 0.15).size      # the bridge is 0.1 um wide
   1
   >>> narrow.without_distance(0.1).size          # not exactly 0.1: none
   0
   >>> enclosure.with_distance(0.05).size         # all six images
   6
   >>> enclosure.with_distance(0.06, None).size
   0
   >>> narrow.with_internal_angle(0.0).size       # parallel edges enclose 0 degrees
   1

``with_length`` on pairs tests each edge of the pair and keeps the pair when
**either** passes -- or, with ``both``, when both do. :data:`davinci.both` is
the reference's spelling of ``both=True``. A two-bound window reads both
edges of a symmetric pair, so its answer does not depend on the order of the
input edges:

.. doctest::

   >>> narrow.with_length(0.5, None).size
   1
   >>> narrow.with_length(0.5, None, both=True).size
   1
   >>> narrow.with_length(0.5, None, davinci.both).size
   1
   >>> narrow.with_length(2.0, None).size          # both edges are 1 um
   0

:ref:`usage-filtering-pairs-by-edge-length` explains why
``without_length(v, both=True)`` is the complement of ``with_length(v)`` on
pairs -- the inversion runs per edge before the two verdicts are joined.

.. seealso::

   KLayout: ``EdgePairs#polygons``, ``first_edges``, ``second_edges``,
   ``edges`` (this engine's :meth:`~davinci.Layer.to_edges`),
   ``with_distance``, ``with_internal_angle`` and ``with_length``. The
   merging of touching markers by ``polygons`` is this engine's and is noted
   above.

   :ref:`usage-from-pairs-to-polygons-and-edges` for which edge is first and
   the exact enlargement; :doc:`checks` for the checks that produce pairs;
   :ref:`api-layer` for the signatures.
