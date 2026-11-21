.. _syntax-8-corners-and-angles:

Corners and angles
==================

Three commands answer questions about direction, and two of them share a
name. :meth:`~davinci.Layer.with_angle` on an **edge** layer keeps the edges
running at an angle; the same method on a **polygon** layer is the corner
filter, keeping the corners whose turn falls in a window; and
:meth:`~davinci.Layer.corners` marks corners with small boxes. They use three
different conventions for the angle, and this page states each one.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   poly = layout.read_layer(30, 0)
   poly_edges = poly.to_edges()

``with_angle`` on an edge layer
-------------------------------

On an edge layer it filters edges by their own direction, measured without
the edge's sense in ``[-90, 90]``: a vertical edge reads ``+90`` whichever way
it was written, and a value outside that range is refused. One bound is an
**exact** match; two bounds are the half-open window ``[min, max)``.

.. code-block:: python

   edges.with_angle(45.0)                    # exact
   edges.with_angle(0.0, 45.0)               # the half-open window [min, max)
   edges.with_angle(45.0, davinci.absolute)  # compare the MAGNITUDE
   edges.with_angle("ortho")                 # a named family

The named families are :data:`~davinci.ortho`, :data:`~davinci.diagonal` and
:data:`~davinci.diagonal_only`; :data:`~davinci.absolute` compares the
magnitude, so ``with_angle(45, absolute)`` keeps both diagonals. The fixture's
poly layer has two boxes and one triangle whose hypotenuse runs at -45°:

.. doctest::

   >>> poly_edges.size
   11
   >>> poly_edges.with_angle(-45.0).size
   1
   >>> poly_edges.with_angle(45.0).size             # exact: the other diagonal, none
   0
   >>> poly_edges.with_angle(45.0, davinci.absolute).size
   1
   >>> poly_edges.with_angle(davinci.ortho).size    # horizontal or vertical
   10
   >>> poly_edges.with_angle("diagonal_only").size
   1
   >>> poly_edges.with_angle(-90.0, 0.0).size       # a half-open window
   1
   >>> poly_edges.with_angle(135.0)
   Traceback (most recent call last):
   ValueError: edge angles lie within [-90, 90]

Nothing here forms an angle: the test is a comparison of cross and dot
products between two integer directions, so a 45-degree edge is classified
exactly at any coordinate magnitude. A zero-length edge passes no filter in
either direction.

``with_angle`` on a polygon layer is the corner filter
------------------------------------------------------

On a polygon layer the same name answers edge **pairs** -- the edge running
into the corner and the edge running out of it, in that order, as KLayout
0.30.9 writes them, at every corner whose angle falls in the window -- and the angle
is the corner's, measured over the whole circle: 180 is a straight
continuation, a convex right angle reads 90 and a concave one 270.

.. code-block:: python

   polys.with_angle(0.0, 87.0)      # the corners sharper than 87 degrees
   polys.with_angle(270.0)          # the concave right angles
   polys.without_angle(0.0, 87.0)   # the corners that are NOT sharper than 87

.. doctest::

   >>> acute = poly.with_angle(0.0, 87.0)
   >>> acute.size, acute.lay_type            # the triangle's two 45-degree corners
   (2, 'edge_pair')
   >>> poly.without_angle(0.0, 87.0).size    # the other nine corners
   9
   >>> poly.with_angle(90.0).size            # the convex right angles
   9
   >>> poly.with_angle(270.0).size           # no concave corner in this layer
   0

The receiver is merged first, and a vertex whose two edges are collinear -- a
merge seam, the foot of a hole's cut line -- is not a corner in either half.
:data:`~davinci.absolute` and the family words are refused on a polygon, as
the reference refuses them:

.. doctest::

   >>> poly.with_angle(45.0, davinci.absolute)
   Traceback (most recent call last):
   TypeError: with_angle('absolute') is an EDGE option; ...

.. note::

   The corner filter answers on any layer, flattening a deep one in C++
   first (:doc:`deep_and_flat`). The edge form is deep.

``corners`` is the marker form
------------------------------

:meth:`corners(*bounds) <davinci.Layer.corners>` returns square markers on
the corners whose turn matches, one angle for an exact match or two for an
inclusive range, as a **polygon** layer. The answer keeps the hierarchy: the
fixture's stored metal rows have 24 convex right-angle corners, the child
cell's square counted once, and 8 concave ones (four in the bridged shape,
four around the donut's hole); :meth:`~davinci.Layer.count` gives the placed
count, with the square's four corners six times:

.. doctest::

   >>> metal1.corners(-90.0).size, metal1.corners(-90.0).lay_type
   (24, 'polygon')
   >>> metal1.corners(-90.0).count()
   44
   >>> metal1.corners(90.0).size
   8
   >>> poly.corners(-135.0).size            # the triangle's two 45-degree corners
   2

.. warning::

   **The two commands disagree about the sign, and both are the reference's.**
   In :meth:`~davinci.Layer.corners` a **positive** angle is a **concave**
   corner (``corners(90.0)`` is the eight concave right angles above); in the
   corner filter :meth:`~davinci.Layer.with_angle` a convex right angle reads
   ``90`` and a concave one ``270``. They are different commands sharing a
   vocabulary, not two spellings of one.

.. seealso::

   KLayout: ``Edges#with_angle`` (with ``ortho``, ``diagonal``,
   ``diagonal_only`` and ``absolute``), ``Region#with_angle`` (the corner
   filter, over the whole circle) and ``Region#corners`` (the marker form, a
   positive angle being concave). The conventions above are KLayout's own.

   :ref:`usage-filtering-edges-by-angle-and-by-length` for how an angle is
   classified without forming one; :doc:`edges` for the other edge commands;
   :ref:`api-layer` for the signatures.
