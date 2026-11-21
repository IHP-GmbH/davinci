.. _syntax-4-row-filters-selecting-by-a-shape-s-own-properties:

Row filters -- selecting by a shape's own properties
====================================================

A row filter keeps the polygons whose own measurement -- area, perimeter, a
bounding-box side, a ratio, a shape class -- falls in a window, and changes no
coordinate. It reads the receiver merged (:doc:`how_to_read`), and the answer
is a **reference** (a ``polygon_ref``): the answer holds an index array over
the rows it keeps, not a copy of their geometry. Every
``with_*`` has a ``without_*`` complement over the same rows: the plain
complement of the same window, never a second predicate.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   poly = layout.read_layer(30, 0)

Windows, once more
------------------

One bound is an **exact** match; two are ``min <= v < max`` with ``None`` for
an open end (:doc:`how_to_read`). The fixture's metal layer stores four
polygons in the top cell, of 2.1, 3.0, 8.0 and 10.0 µm², and a 1.0 µm² square
in a child cell placed six times. The layer is small, so the C++ route
answers on its ten placed polygons (:doc:`deep_and_flat`), and the counts
below are theirs:

.. doctest::

   >>> metal1.with_area(1.0).size            # exactly 1.0: the six placed squares
   6
   >>> metal1.with_area(1.0, 8.0).size       # six squares, 2.1 and 3.0 -- the 8.0 row is out
   8
   >>> metal1.with_area(5.0, None).size      # at least 5.0
   2
   >>> metal1.without_area(5.0, None).size   # the complement
   8
   >>> metal1.with_area(1.0).lay_type        # a reference, no geometry copied
   'polygon_ref'

.. _syntax-size-and-extent:

Size and extent
---------------

.. list-table::
   :header-rows: 1

   * - command
     - measures
   * - :meth:`with_area <davinci.Layer.with_area>` / :meth:`without_area <davinci.Layer.without_area>`
     - Polygon area.
   * - :meth:`with_perimeter <davinci.Layer.with_perimeter>` / :meth:`without_perimeter <davinci.Layer.without_perimeter>`
     - Polygon perimeter.
   * - :meth:`with_bbox_width <davinci.Layer.with_bbox_width>` / :meth:`without_bbox_width <davinci.Layer.without_bbox_width>`
     - Bounding-box X extent.
   * - :meth:`with_bbox_height <davinci.Layer.with_bbox_height>` / :meth:`without_bbox_height <davinci.Layer.without_bbox_height>`
     - Bounding-box Y extent.
   * - :meth:`with_bbox_min <davinci.Layer.with_bbox_min>` / :meth:`without_bbox_min <davinci.Layer.without_bbox_min>`
     - The **smaller** bbox side.
   * - :meth:`with_bbox_max <davinci.Layer.with_bbox_max>` / :meth:`without_bbox_max <davinci.Layer.without_bbox_max>`
     - The **larger** bbox side.
   * - :meth:`with_holes <davinci.Layer.with_holes>` / :meth:`without_holes <davinci.Layer.without_holes>`
     - How many holes the outline encloses.

.. doctest::

   >>> metal1.with_perimeter(4.0, None).size     # each of the ten is at least 4 um around
   10
   >>> metal1.with_bbox_width(5.0, None).size    # the two 10 um bars
   2
   >>> metal1.with_bbox_height(1.0).size         # exactly 1 um tall (six placed squares)
   8
   >>> metal1.with_bbox_max(2.0, None).size      # longer side at least 2 um
   4
   >>> metal1.with_holes().size, metal1.without_holes().size
   (1, 9)

.. note::

   :meth:`~davinci.Layer.with_holes` counts the holes of the **merged**
   polygons. Neither GDS nor OASIS has a hole record -- a donut is stored as
   one outline with a cut line back to the outer boundary, as the one above
   was -- and the merge turns that outline into a polygon with a hole, so it
   counts; so does a ring drawn as four abutting bars. Under
   :meth:`~davinci.Layer.raw` the outlines are read as drawn and a file-read
   donut has none. The reference's ``with_holes`` reads the same files the
   same way, and the hole count follows it for keyholes cut into one ring and
   for holes that touch at a corner. With no bound it
   keeps the polygons with at least one hole.

.. _syntax-ratios:

Ratios
------

.. list-table::
   :header-rows: 1

   * - command
     - measures
   * - :meth:`with_area_ratio <davinci.Layer.with_area_ratio>` / :meth:`without_area_ratio <davinci.Layer.without_area_ratio>` · :meth:`area_ratio <davinci.Layer.area_ratio>`
     - Bbox area over polygon area.
   * - :meth:`with_bbox_aspect_ratio <davinci.Layer.with_bbox_aspect_ratio>` / :meth:`without_bbox_aspect_ratio <davinci.Layer.without_bbox_aspect_ratio>` · :meth:`bbox_aspect_ratio <davinci.Layer.bbox_aspect_ratio>`
     - Bbox longer side over shorter.
   * - :meth:`with_relative_height <davinci.Layer.with_relative_height>` / :meth:`without_relative_height <davinci.Layer.without_relative_height>`
     - Bbox height over width.

``area_ratio`` and ``bbox_aspect_ratio`` are the deck spellings of the
``with_`` forms. A **ratio window closes both ends** -- the reference registers
its ratio filters with both bounds included -- so ``with_area_ratio(1, 1)`` is
"box over polygon exactly 1", every rectangle:

.. doctest::

   >>> metal1.with_area_ratio(1, 1).size
   8
   >>> metal1.area_ratio(1, 1).size
   8
   >>> metal1.with_bbox_aspect_ratio(10, 10).size   # the 10 x 1 bar
   1
   >>> metal1.with_relative_height(1, 1).size       # as tall as wide: six squares and the donut
   7

The native C++ filter converts bounds
with ``Fraction(str(value))`` and compares rational ratios using integer
arithmetic; a bound of ``1.270`` becomes 127/100. A separate hierarchy-audit
shortcut for area and aspect ratios uses doubles, but declines windows close
to a boundary so the exact native ring filter can answer them.
:ref:`usage-filtering-polygons-by-what-they-measure` has the numbers the PDK decks rely on (a 64-sided polygon reads about 1.2753).

.. _syntax-shape-class:

Shape class
-----------

These take no arguments. On copies placed with an off-quarter rotation or a
magnification and lying apart, the box, square and rectilinear classes are
decided in each cell's own frame, as KLayout does in deep mode
(:doc:`deep_and_flat`).

.. list-table::
   :header-rows: 1

   * - command
     - keeps
   * - :meth:`rectangles() <davinci.Layer.rectangles>` / :meth:`non_rectangles() <davinci.Layer.non_rectangles>`
     - Four-point axis-parallel rectangles.
   * - :meth:`squares() <davinci.Layer.squares>` / :meth:`non_squares() <davinci.Layer.non_squares>`
     - Four-point axis-parallel squares.
   * - :meth:`rectilinear() <davinci.Layer.rectilinear>` / :meth:`non_rectilinear() <davinci.Layer.non_rectilinear>`
     - Every edge axis-parallel / at least one sloped edge.

.. doctest::

   >>> metal1.rectangles().size, metal1.non_rectangles().size   # six squares and two bars
   (8, 2)
   >>> metal1.squares().size                 # the child cell's 1 x 1 square, placed six times
   6
   >>> poly.rectilinear().size, poly.non_rectilinear().size   # the triangle is sloped
   (2, 1)

.. warning::

   **rectangles counts vertices, not area.** A stored rectangle with one extra
   collinear vertex is a non-rectangle under ``raw().rectangles()``. Under the
   default merged semantics the filter sees the merged outline, and a
   **generated** ring carries no such vertex -- :meth:`~davinci.Layer.merged`,
   the booleans and :meth:`~davinci.Layer.sized` drop every collinear joint on
   the way out -- so the same rectangle **is** a box there, with or without an
   explicit ``merged()``.
   :meth:`~davinci.Layer.rectilinear` is weaker: an L, a staircase and a
   cut-line donut all pass it and none of them is a box.

.. seealso::

   KLayout: ``Region#with_area``, ``with_perimeter``, ``with_bbox_width``,
   ``with_bbox_height``, ``with_bbox_min``, ``with_bbox_max``, ``with_holes``,
   ``with_area_ratio``, ``with_bbox_aspect_ratio``, ``with_relative_height``,
   ``rectangles``, ``squares``, ``rectilinear`` and their ``non_`` /
   ``without_`` complements -- the same windows, the same half-open rule for
   lengths and areas and the same closed rule for ratios.

   :ref:`usage-filtering-polygons-by-what-they-measure` for the reasoning and
   the deck idioms; :doc:`relational_selectors` for selecting against another
   layer; :ref:`api-layer` for the signatures.
