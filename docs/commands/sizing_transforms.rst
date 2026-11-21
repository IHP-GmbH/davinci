.. _syntax-3-sizing-transforms-and-morphology:

Sizing, transforms and morphology
=================================

These commands **generate** new coordinates from a polygon layer: an outline
grown or shrunk, moved, rotated, smoothed; the hulls, the holes, the bounding
boxes. Results own their generated rows. Output merging depends on the command:
:meth:`~davinci.Layer.extents` returns boxes per input object, and
:meth:`~davinci.Layer.middle` returns per-object markers without unioning them.
Call :meth:`~davinci.Layer.merged` when their union is needed. This page
covers the command table, the five corner modes of :meth:`~davinci.Layer.sized`,
and what a shrink does to a thin feature.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   poly = layout.read_layer(30, 0)

The commands
------------

.. list-table::
   :header-rows: 1

   * - command
     - answers
   * - :meth:`sized(d) <davinci.Layer.sized>` · ``sized(dx, dy)`` · ``sized(d, mode)``
     - Polygons offset outward, or inward if negative. **Merged before and
       after** -- except that two shapes which come to touch at a single point
       stay two polygons, as the reference's sizing keeps them.
   * - :meth:`smoothed(d, hv_keep=False) <davinci.Layer.smoothed>`
     - Vertices removed while the outline stays within ``d``. ``hv_keep``
       preserves vertices on horizontal or vertical edges.
   * - :meth:`rounded_corners(inner, outer, points) <davinci.Layer.rounded_corners>`
     - Corners replaced by circle segments. ``inner`` is the concave radius,
       ``outer`` the convex, ``points`` the segments per full circle.
   * - :meth:`moved(dx, dy) <davinci.Layer.moved>` · :meth:`move(dx, dy) <davinci.Layer.move>`
     - The layer shifted by a vector in layout coordinates. For a deep
       polygon receiver under bending placements, the vector is taken back
       to each copy's cell frame and rounded there before placement. This
       can differ from moving the already placed copy by up to one dbu.
   * - :meth:`rotated(degrees) <davinci.Layer.rotated>` · :meth:`rotate(degrees) <davinci.Layer.rotate>`
     - Rotated counter-clockwise by ``degrees``.
   * - :meth:`scaled(factor) <davinci.Layer.scaled>`
     - Magnified.
   * - :meth:`transformed(rotation, magnification, mirror, dx, dy) <davinci.Layer.transformed>`
     - One affine transformation.
   * - :meth:`snapped(*grids) <davinci.Layer.snapped>` · :meth:`snap(*grids) <davinci.Layer.snap>`
     - Every vertex forced onto a grid.
   * - :meth:`hulls() <davinci.Layer.hulls>`
     - The outer boundaries, holes gone.
   * - :meth:`holes() <davinci.Layer.holes>`
     - The holes inside the polygons, as polygons.
   * - :meth:`extents() <davinci.Layer.extents>`
     - Each merged polygon's bounding box, as a polygon layer -- one box per
       row, **not merged**. On copies placed with an off-quarter rotation or a
       magnification and lying apart, the box is taken in each cell's own
       frame, as KLayout does in deep mode (so is
       :meth:`~davinci.Layer.extent_refs`'s).
   * - :meth:`middle() <davinci.Layer.middle>`
     - A two-by-two dbu box on every row's bounding-box centre.

The fixture's metal layer holds five stored rows -- a square in a child cell,
two bars 0.2 µm apart, a shape whose two halves are joined by a 0.1 µm bridge,
and a donut:

.. doctest::

   >>> metal1.sized(0.5).size         # the bars merge, the donut's hole closes
   3
   >>> metal1.extents().size          # one box per merged polygon
   5
   >>> metal1.holes().size
   1
   >>> str(metal1.holes().area())
   '1'

.. note::

   The transforms, :meth:`~davinci.Layer.hulls`, :meth:`~davinci.Layer.middle`,
   :meth:`~davinci.Layer.smoothed`, :meth:`~davinci.Layer.rounded_corners` and
   :meth:`~davinci.Layer.extent_refs` answer on the C++ route whatever the
   layer (:doc:`deep_and_flat`). The poly layer below is drawn in the top
   cell only:

   .. doctest::

      >>> poly.flatness_ratio
      1.0
      >>> str(poly.bbox)
      '(0.3,-3.5;23,1)'
      >>> str(poly.moved(1.0, 0.0).bbox)
      '(1.3,-3.5;24,1)'
      >>> str(poly.rotated(90.0).bbox)
      '(-1,0.3;3.5,23)'
      >>> str(poly.scaled(2.0).bbox)
      '(0.6,-7;46,2)'
      >>> poly.hulls().size, poly.middle().size
      (3, 3)
      >>> poly.rounded_corners(0.1, 0.1, 16).sizes   # vertices per ring
      array([16, 16, 16])

.. _syntax-sized-corner-modes:

``sized`` corner modes
----------------------

The mode names the cap applied where the offset **opens** a corner -- convex
under growth, concave under a shrink. On the side it closes there is no mode to
choose.

.. list-table::
   :header-rows: 1

   * - mode
     - bend angle
   * - :data:`~davinci.diamond_limit`
     - 0°
   * - :data:`~davinci.octagon_limit`
     - 45°
   * - :data:`~davinci.square_limit`
     - 90° -- **the default**
   * - :data:`~davinci.acute_limit`
     - 135°
   * - :data:`~davinci.no_limit`
     - unlimited miter

Both spellings work -- the marker and its string:

.. doctest::

   >>> a = metal1.sized(0.5, davinci.octagon_limit)
   >>> b = metal1.sized(0.5, "octagon_limit")
   >>> a.size == b.size
   True

Each offset edge's foot is extended by ``d · tan(θ/2)`` before the two are
joined, where θ is the mode's bend angle. A corner whose full miter needs less
than that lands on the miter point; one that needs more is cut at the cap.

.. note::

   On sloped (non-Manhattan) shapes, growth can still differ from KLayout:
   in the 1.3.0 comparison of 108 random scenes it differed from KLayout
   0.30.9's answer in 42, and 1.3.1 does not change sizing; rectilinear
   shapes matched in each case tested
   (:doc:`../changelog`, 1.3.0 *Correctness* and *Known issues*).

A shrink keeps what the offset leaves
-------------------------------------

A feature thinner than twice an inward offset is consumed, and a feature that
is *part* of a shape is consumed on its own: a U whose base is too thin comes
back as its two arms, a plate with a slit as the cores either side of it. That
is the reference's answer, so ``(metal - slit).sized(-15).sized(15)`` and
``vias.sized(+d).sized(-d)`` mean what the decks that write them mean.

The fixture's bridged shape shows it: its 0.1 µm bridge is consumed by a
0.06 µm inward offset and the two halves come back as separate rows.

.. doctest::

   >>> metal1.sized(-0.06).size       # ten placed shapes become eleven: the bridge is gone
   11
   >>> metal1.sized(-0.3).size        # the donut's 0.5 um wall is consumed too
   10

.. warning::

   :meth:`~davinci.Layer.sized` merges its output and removes collinear
   vertices, so a rectangle written with an extra vertex becomes a box again.
   Output merging is not a rule for this entire page:
   :meth:`~davinci.Layer.extents` returns boxes per input object, and
   :meth:`~davinci.Layer.middle` returns per-object markers without a union.
   Their overlapping outputs require an explicit ``merged()`` for a union.

.. seealso::

   KLayout: ``Region#sized`` (with its ``mode`` argument in the same five
   names), ``Region#smoothed``, ``Region#rounded_corners``, ``Region#moved``,
   ``Region#rotated``, ``Region#scaled``, ``Region#transformed``,
   ``Region#snapped``, ``Region#hulls``, ``Region#holes``, ``Region#extents``
   and ``Region#middle``. The in-place spellings ``move``, ``rotate`` and
   ``snap`` return a new layer here (:doc:`how_to_read`).

   :doc:`../guide/building_geometry` for the geometry of the corner caps and
   the self-union that consumes a thin feature; :ref:`api-layer` for the
   signatures.
