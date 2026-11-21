.. _syntax-6-edge-commands:

Edge commands
=============

An edge layer holds directed segments -- the boundaries of polygons, or the
edges a check or a selector produced -- and these commands read, cut, extend
and filter them. Get edges with :meth:`~davinci.Layer.to_edges`, a registered
edge layer; the columns alone, built now rather than stored, are
:meth:`~davinci.Layer.edges`. Every rule value is in microns.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   poly = layout.read_layer(30, 0)
   nwell = layout.read_layer(31, 0)
   edges = metal1.to_edges()

The commands
------------

.. list-table::
   :header-rows: 1

   * - command
     - answers
   * - :meth:`inside_part(b) <davinci.Layer.inside_part>` / :meth:`outside_part(b) <davinci.Layer.outside_part>`
     - The parts of the edges strictly inside / not strictly inside a region.
       **Cuts** each edge at the boundary.
   * - :meth:`centers(length, fraction) <davinci.Layer.centers>`
     - The centre part of every edge.
   * - :meth:`start_segments(length, fraction) <davinci.Layer.start_segments>`
     - The part at the beginning of every edge.
   * - :meth:`end_segments(length, fraction) <davinci.Layer.end_segments>`
     - The part at the end of every edge.
   * - :meth:`extended(begin, end, outside, inside) <davinci.Layer.extended>`
     - Each edge extruded into a quadrilateral, one per edge, **not merged**.
   * - :meth:`extended_in(d) <davinci.Layer.extended_in>`
     - Each edge extruded inward, into the polygon it bounds.
   * - :meth:`extended_out(d) <davinci.Layer.extended_out>`
     - Polygons hugging each edge's outside, one per edge.
   * - :meth:`intersections(b) <davinci.Layer.intersections>`
     - The AND parts **plus the crossing points** of two edge layers, as
       degenerate (point) edges; a point that lies on the AND part, its
       ends included, is not added. A layer asked against itself therefore
       answers its own edges and no corner points, as KLayout 0.30.9 does.
   * - :meth:`with_length <davinci.Layer.with_length>` / :meth:`without_length <davinci.Layer.without_length>`
     - The edges whose length falls in a window.
   * - :meth:`with_angle <davinci.Layer.with_angle>` / :meth:`without_angle <davinci.Layer.without_angle>`
     - The edges at an angle -- see :doc:`corners_angles`.
   * - :meth:`extent_refs(spec, mode) <davinci.Layer.extent_refs>`
     - Bbox-relative points, lines or partial boxes, one per row.

The fixture's five stored metal polygons have 32 edges between them. The demo
layer is small, so the C++ route answers on its placed rows
(:doc:`deep_and_flat`): the child cell's square is placed six times, and the
layer answers 52 edges (a merged boundary has no interior seam, so
:meth:`~davinci.Layer.merged` first changes nothing here):

.. doctest::

   >>> edges.size, edges.lay_type
   (52, 'edge')
   >>> metal1.merged().to_edges().size
   52

Whole edges or cut pieces
-------------------------

:meth:`~davinci.Layer.inside` and :meth:`~davinci.Layer.outside` keep whole
edges; :meth:`~davinci.Layer.inside_part` and :meth:`~davinci.Layer.outside_part`
**cut** them at the region's boundary and return the pieces. That is the
distinction to reach for when a rule is about the part of a boundary in a
region rather than about which boundaries are in it. ``edges & region`` and
``edges - region`` cut as well and split the boundary the other way round: an
edge lying exactly **on** the outline is kept by ``&`` and by ``outside_part``,
dropped by ``-`` and by ``inside_part``.

.. doctest::

   >>> edges.inside(nwell).size            # whole edges inside the well
   10
   >>> edges.inside_part(nwell).size       # pieces strictly inside
   8
   >>> edges.outside_part(nwell).size      # more pieces than edges: cut at the boundary
   44
   >>> (edges & nwell).size, (edges - nwell).size
   (10, 42)

The pieces are not joined: an edge laid across a notched region comes back cut
at the notch's vertices as well as at the crossings. The argument's coverage is
read merged, but the cuts fall at its drawn edges as well as at its merged
outline, as KLayout cuts them -- an edge crossing two abutting argument boxes
comes back in two pieces. The receiver is not merged.

Segments and extensions
-----------------------

:meth:`~davinci.Layer.centers` takes a **length first and a fraction second**
-- not two fractions. The part is ``max(edge_length * fraction, length)`` long,
centred on the edge's midpoint. One row comes out per row in, always:
``centers(0, 0)`` is the midpoint as a degenerate edge and ``centers(0, 1.0)``
the edge itself.

.. doctest::

   >>> edges.centers(0, 0.5).size
   52
   >>> edges.start_segments(0, 0.5).size
   52

:meth:`~davinci.Layer.extended` takes its four distances positionally in the
reference's order -- ``begin``, ``end``, ``outside``, ``inside`` -- or by
name. Looking from an edge's start to its end, the **inside is to the right**
and the outside to the left; the store's winding puts material to the right,
so ``inside`` really is into the polygon the edge came from. The result is a
polygon layer, one quadrilateral per edge, **not merged**.

.. doctest::

   >>> hugging = edges.extended_out(0.1)
   >>> hugging.size, hugging.lay_type
   (52, 'polygon')
   >>> edges.extended(inside=0.1).size == edges.extended_in(0.1).size
   True

Length and angle
----------------

An edge's length is the reference's **rounded integer** in database units, and
the window tests that integer (:ref:`usage-filtering-edges-by-angle-and-by-length`).
One bound is exact, two are half-open, ``None`` opens an end:

.. doctest::

   >>> edges.with_length(10.0).size          # exactly 10 um: the bars' long sides
   4
   >>> edges.with_length(1.0, None).size     # at least 1 um
   46
   >>> edges.with_length(None, 1.0).size     # shorter than 1 um
   6
   >>> edges.without_length(10.0).size
   48

:meth:`~davinci.Layer.with_angle` on an edge layer filters by the edge's own
direction, measured without regard to which way it runs, in ``[-90, 90]``:

.. doctest::

   >>> poly.to_edges().with_angle(-45.0).size      # the triangle's hypotenuse
   1
   >>> poly.to_edges().with_angle("ortho").size    # horizontal or vertical
   10

:doc:`corners_angles` has the named families, ``absolute``, and the corner
filter that shares the name on a polygon receiver.

Bbox-relative references
------------------------

:meth:`~davinci.Layer.extent_refs` takes a named reference (``"center"``,
``"bl"``, ``"left"``, with or without the reference's leading colon), or two
relative coordinates for a point, or four for a box or line -- 0 for the box
bottom/left, 1 for its top/right -- plus at most one output mode:
:data:`davinci.as_boxes` (the default) makes polygons, :data:`davinci.as_dots`
makes edges.

.. doctest::

   >>> poly.extent_refs("center").size, poly.extent_refs("center").lay_type
   (3, 'polygon')
   >>> poly.extent_refs("center", davinci.as_dots).lay_type
   'edge'

.. note::

   :meth:`~davinci.Layer.intersections` and :meth:`~davinci.Layer.extent_refs`
   answer on the C++ route whatever the layer (:doc:`deep_and_flat`).

.. seealso::

   KLayout: ``Edges#inside_part``, ``outside_part``, ``centers``,
   ``start_segments``, ``end_segments``, ``extended``, ``extended_in``,
   ``extended_out``, ``intersections``, ``with_length``, ``with_angle`` and
   ``Region#extent_refs`` (with ``as_boxes`` / ``as_dots``). The edge
   booleans ``&`` and ``-`` against a region are KLayout's ``Edges#&`` /
   ``Edges#-`` with a region operand.

   :ref:`usage-clipping-edges-to-a-region-and-taking-their-centres` for the
   boundary cases; :doc:`edge_pairs` for the edges a check returns;
   :ref:`api-layer` for the signatures.
