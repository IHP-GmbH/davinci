.. _usage-5-bounding-boxes-and-the-whole-layer-answers:

Bounding boxes, and the whole-layer answers
===========================================

Most commands answer with a layer. Three on this page answer with a value -- an
area, a bounding box, whether there are rows at all -- as do ``perimeter()`` (a
:class:`~davinci.ScaledInteger`), ``count()`` and ``hier_count()`` (integers),
covered in :doc:`../commands/measurements` -- and two per-variant arrays
answer the bounding-box question for the hierarchy. None of the values is a
float: an area is an exact integer paired with its scale, a box holds the
coordinates the columns hold, and a deck's ratio is a fraction until the deck
decides otherwise.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   via = layout.read_layer(19, 0)
   poly = layout.read_layer(30, 0)

The per-variant bounding boxes
------------------------------

.. doctest::

   >>> metal1.local_bbox_array      # per variant: what its OWN geometry spans
   <BBoxArray variants=2 occupied=2>
   >>> b = metal1.deep_bbox_array   # per variant: what its whole SUBTREE spans
   >>> b.x_ll, b.y_ur
   (array([0, 0], dtype=int32), array([6000, 1000], dtype=int32))
   >>> b.has                        # does this variant's subtree carry any of this layer
   array([ True,  True])
   >>> b.of(0)                      # one box, (x_ll, y_ll, x_ur, y_ur) in dbu
   (0, -3000, 18000, 6000)
   >>> b.of(1)
   (0, 0, 1000, 1000)

Both are one row per cell-transform variant (:ref:`usage-the-placement-tables`).
Variant 0 is ``TOP``: its own metal spans ``y`` from -3000 to -1000, but its
subtree reaches 6000 because ``CHILD`` is placed up to ``y = 5000``. The deep
boxes are computed by a level pass, never by expanding placements -- an array
reference contributes its span arithmetically, so a 200 x 200 lattice costs
two minima and two maxima rather than 40,000 placements.

The two arrays' columns are NumPy arrays, like a layer's own columns.

.. _usage-the-three-commands-that-return-a-value-not-a-layer:

The three commands that return a value, not a layer
---------------------------------------------------

.. doctest::

   >>> metal1.area()         # ScaledInteger -- the exact total, in square microns
   <davinci.ScaledInteger 29.1 um2 value=29100000 dbu=1000>
   >>> metal1.bbox           # Box -- the whole layer's box, or an explicitly empty one
   <davinci.Box (0,-3;18,6) dbu=1000 coord=int32>
   >>> metal1.is_empty()     # bool -- are there any rows at all
   False

.. note::

   ``bbox`` is a **property** and ``is_empty`` is a **method**, because that
   is how the PDK decks spell them (``chip_bbox = CHIP.bbox``,
   ``seal_l_l1.is_empty()``). ``area()`` is a call too. :doc:`../commands/how_to_read`
   lists which names are read and which are called.

The area is the merged area -- an overlap counts once -- and is the
**placed** total: ``CHILD``'s one square is counted six times, once per
placement, so 29.1 um² is 6 x 1 + 10 + 8 + 2.1 + 3. The total, and the filter
form below, are computed in C++ (see :doc:`../internals/cpp_route`) from the merged region, as exact
integers. ``bbox`` accepts a polygon layer or an edge layer and bounds both
endpoints of every edge:

.. doctest::

   >>> poly.to_edges().bbox == poly.bbox
   True

``area`` splits on its arity
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With no argument :meth:`~davinci.Layer.area` is the whole-layer reduction
above. With one or two bounds it is the **filter** -- it delegates to
:meth:`~davinci.Layer.with_area` and returns a layer -- which is what
``contbar.area(0.0, cntb_a1_area)`` in a deck means. KLayout keeps the same
two meanings under ``Region#area`` and ``Region#with_area``, and so does this:

.. doctest::

   >>> metal1.area(0.0, 2.0)                 # a polygon_ref, NOT a number
   <davinci.Layer 8/0 polygon_ref size=6 coord=int32>
   >>> metal1.area(0.0, 2.0).size
   6

Exact values
^^^^^^^^^^^^

Area follows the integer DBU convention: each polygon's doubled area is floored
to whole square DBU before the sum, and ``.microns`` converts that integer
exactly. Nothing here is a float. An area's total in square microns is rarely a
representable one, and a deck typically uses it in a ratio where the scale
cancels -- so a :class:`~davinci.ScaledInteger` carries an integer numerator
beside its scale and divides only when asked, exactly:

.. doctest::

   >>> total = poly.area()
   >>> total.value                            # int -- exact, in square dbu
   2400000
   >>> total.microns                          # Fraction -- exact, in square microns
   Fraction(12, 5)
   >>> str(total)
   '2.4'
   >>> small = poly.with_area(0.0, 1.0)       # the two shapes under 1 um2
   >>> small.area() / poly.area()             # the deck's ratio, unrounded
   Fraction(7, 12)

.. warning::

   A :class:`~davinci.ScaledInteger` is not a number you can pass to
   ``float()``; ask for ``.value`` (dbu), ``.microns`` (a
   :class:`~fractions.Fraction`) or ``str()`` (microns, printed exactly). The
   refusal is the point: a deck that compares ``layer.area() >= limit``
   compares exactly, and one that wants a decimal decides where to round.

Boxes
^^^^^

.. doctest::

   >>> box = metal1.bbox
   >>> str(box)                              # "(x_ll,y_ll;x_ur,y_ur)" in microns
   '(0,-3;18,6)'
   >>> box.empty
   False
   >>> box.coords_dbu                        # (x_ll, y_ll, x_ur, y_ur) integers, or None
   (0, -3000, 18000, 6000)
   >>> box.width, box.height                 # ScaledInteger, microns, exact
   (<davinci.ScaledInteger 18 um value=18000 dbu=1000>, <davinci.ScaledInteger 9 um value=9000 dbu=1000>)
   >>> str(box.left), str(box.bottom), str(box.right), str(box.top)
   ('0', '-3', '18', '6')
   >>> box.area
   <davinci.ScaledInteger 162 um2 value=162000000 dbu=1000>

The comparisons are exact too: two :class:`~davinci.ScaledInteger` values compare
with ``<``, ``<=``, ``>``, ``>=`` and ``==`` without a float, and ``record()`` on
either class hands back its fields as a plain dict. ``box.to_polygon_set()`` turns
a box back into a polygon layer holding its one rectangle -- the deck spelling
``chip_bbox.to_polygon_set()`` -- and holds nothing for an empty box.

**An empty box is not the point box at the origin.** A layer with no
vertices has no box and says so; ``(0,0,0,0)`` is a real answer a different
layer really gives. The corners are coordinates copied straight out of the
columns -- no difference is taken to build one -- so a layer spanning the
whole signed range reports it exactly.

.. doctest::

   >>> nothing = poly.with_area(100.0, None)  # a selection that keeps no row
   >>> nothing.size, nothing.is_empty()
   (0, True)
   >>> str(nothing.bbox), nothing.bbox.empty, nothing.bbox.coords_dbu
   ('()', True, None)
   >>> nothing.area()
   <davinci.ScaledInteger 0 um2 value=0 dbu=1000>

**Object emptiness is not geometric emptiness.** A row with no vertices has
zero area and an absent box. Point and collinear rows also have zero area,
but their existing coordinates give a degenerate bounding box, which can
have zero width or height. ``is_empty()`` asks whether there are **rows**:
an existing row is nonempty by that test even if it has no coordinates.

Where the hierarchy still shows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On a hierarchical layer the three values answer for an **owner** -- a read
layer, a merge, a boolean's result -- as shown above, and for a
**reference** taken from it too; ``bbox`` answers on a deep **edge** layer as
well. A selection that keeps rows of a placed cell answers with the
**placed** total, as its owner does: here the selection keeps ``CHILD``'s
square, and its six placements give six rows and 6 um².

.. doctest:: deep_reference

   >>> deep_sel = metal1.with_area(0.0, 2.0)       # CHILD's square, placed six times
   >>> deep_sel.size
   6
   >>> deep_sel.area()
   <davinci.ScaledInteger 6 um2 value=6000000 dbu=1000>

Placed scalar answers do not necessarily materialize a flat layer. A deep
selected polygon's ``bbox`` reduces its coordinates through the placement
tree with ``scalar_reduce``. Instrumented region builds and cached host-view
builds emit ``[FLAT]`` events when logging is enabled; direct polygon and
property projections do not, and the scalar bbox reduction does not emit
such an event. :doc:`flattening` explains when a flat layer is built, and
:doc:`logging` describes the events that are counted. The per-variant boxes
above are the hierarchical form of ``bbox``.

.. seealso::

   :doc:`/api/results` -- :class:`~davinci.Box` and
   :class:`~davinci.ScaledInteger`, every attribute. :doc:`/api/arrays` --
   :class:`~davinci.arrays.BBoxArray`. :doc:`../commands/measurements` --
   ``count``, ``hier_count``, ``perimeter`` and the other scalars.
   KLayout's ``Region#area``, ``Region#bbox`` and ``Region#is_empty?`` are
   the counterparts; KLayout's area is a float in square microns (or an
   integer in square dbu), where this engine answers the exact
   :class:`~davinci.ScaledInteger` and lets the deck decide when to round.
