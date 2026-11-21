.. _usage-7-selecting-rows:

Selecting rows
==============

A selection answers *which existing rows satisfy this question?* without
changing a coordinate. This chapter covers relations between polygon layers,
measurement and shape filters, the corresponding edge relations, exact angle
and length windows, and the commands that cut an edge at a region boundary.
Every answer is a reference into its owner, so the examples also show what a
selection costs.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   poly = layout.read_layer(30, 0)
   nwell = layout.read_layer(31, 0)

A select keeps some of a layer's rows and changes no coordinate. The answer is a
REFERENCE — a ``polygon_ref`` or an ``edge_ref`` — which owns nothing, names the rows
it kept, and is an ordinary layer everywhere else. A select of a select stays one
hop. A RELATION reads its receiver merged, so the rows it keeps are rows of the
receiver's MERGED polygons (or merged edges) and the reference points into that
merged view; a ``raw()`` receiver keeps its rows as drawn.

**On a CPU run these run in C++.** The relations (``interacting``,
``inside``, ``outside``, ``overlapping``, ``covering`` and their twins), the
area, perimeter, bbox, ratio, shape (``squares``, ``rectangles``,
``rectilinear``) and hole filters, ``select``, ``with_angle``,
``with_length``, ``inside_part`` / ``outside_part`` and ``centers`` are
answered by the geometry core in ``davinci._kernel`` (the C++ route;
``davinci.cpproute.log_summary()`` logs the C++ answers of any run).
:doc:`../internals/cpp_route` has the details.

.. doctest::

   >>> touching = metal1.interacting(poly)
   >>> touching.size, touching.lay_type, touching.is_ref
   (2, 'polygon_ref', True)
   >>> metal1.inside(nwell).size, metal1.with_area(5.0, None).size
   (2, 2)

.. code-block:: python

   a, b = layout.read_layer(55, 0), layout.read_layer(56, 0)

   a.interacting(b)          # shares at least one point with b
   a.inside(b)               # lies wholly inside b's merged region
   a.outside(b)              # shares no AREA with b -- a touch is still outside
   a.covering(b)             # wholly encloses a row of b, sharing area
   a.overlapping(b)          # shares non-zero area
   a.in_(b)                  # its ring is one of b's values, exactly

Each has a ``not_`` twin, and ``select_inside`` / ``select_not_inside`` are ``inside`` and
``not_inside`` under the reference's in-place names. ``interacting``,
``not_interacting``, ``covering`` and ``not_covering`` also take a partner COUNT — one
bound for ``>= N``, two for a closed window, and the count is over the argument's
distinct MERGED polygons: two abutting argument rows are one partner, and one
partner touching a row at two places counts once. A ``raw()`` argument counts
each row as drawn.

.. code-block:: python

   a.interacting(b, 2)       # at least two distinct partners
   a.interacting(b, 1, 2)    # one or two, both bounds inclusive
   a.not_interacting(b, 1, 1)   # count < 1 OR count > 1 -- not the plain complement

.. _usage-filtering-polygons-by-what-they-measure:

Filtering polygons by what they measure
---------------------------------------

These keep rows by a number or a shape rather than by a relation to another
layer. They are per-row, they change no coordinate, and the answer is a
``polygon_ref`` like every other select.

.. code-block:: python

   a.with_area(0.5, 2.0)             # area in square microns
   a.with_perimeter(4.0, None)       # perimeter in microns
   a.with_bbox_width(None, 3.0)      # the X extent of the bounding box
   a.with_bbox_height(1.0, 2.0)      # the Y extent
   a.with_bbox_max(2.0)              # the LARGER of the two sides, exactly
   a.with_bbox_min(0.5, None)        # the smaller of the two
   a.with_holes()                    # at least one hole -- see below
   a.without_holes()                 # none at all

   a.with_area_ratio(1.270, 1.276)         # bbox area / polygon area
   a.with_bbox_aspect_ratio(1, 1)          # larger bbox side / smaller
   a.area_ratio(1.270, 1.276)              # the deck spelling of the same two
   a.bbox_aspect_ratio(1, 1)

   a.squares()                       # four points, axis-parallel, w == h
   a.rectangles()                    # four points, axis-parallel
   a.rectilinear()                   # every edge axis-parallel
   a.non_squares(); a.non_rectangles(); a.non_rectilinear()

Every one of the ``with_*`` filters has a ``without_*`` twin, which is the PLAIN
COMPLEMENT of the same window and never a second predicate. One bound is an
EXACT match; two are ``(min, max)`` with ``None`` for an open bound.

**There are two window conventions and both are the reference's.** A LENGTH or
an AREA window is half-open — ``min <= v < max``, so a row exactly on the upper
bound is dropped. A RATIO window closes BOTH ends, because the reference
registers its ratio filters with ``min_included`` and ``max_included`` defaulting to
true. ``with_bbox_height(1.0, 2.0)`` drops a row two microns tall;
``with_area_ratio(1, 2)`` keeps a row whose ratio is exactly 2.

**``area_ratio`` is the BOX over the POLYGON.** A rectangle reads 1, an L reads
1.5625, a triangle reads 2 — a bigger number is a WORSE fit. It is what both PDK
decks use to find a circle: a 64-sided polygon reads about 1.2753, inside their
``(1.270, 1.276)`` window, and a vertex-first octagon reads 1.4142, outside it. An
empty polygon reads 0 by definition rather than by a division.

**``bbox_aspect_ratio`` is LARGER over SMALLER, not width over height.** A
2000 × 1000 row and a 1000 × 2000 row both read 2.0. A bounding box whose
smaller side is under one dbu reads 0, which is the reference's own guard.

**The comparison is exact.** The ratio stays a fraction of integers, the
bound is read from its printed digits and the two are compared by
cross-multiplication, so a bound of ``1.270`` means exactly 127/100 and a row
whose ratio is exactly the bound lands on the side the window says.

**``with_holes`` counts the holes of the MERGED receiver.** Neither GDS nor
OASIS has a hole record: a ring with a hole arrives as ONE outline with a cut
stitched to the inner boundary. The merge turns that cut into a real hole, as
the reference's DRC layer does, so a keyhole donut read from a file has one
hole here, and so does a guard ring drawn as four bars. Only a ``raw()``
receiver reads the outlines as drawn, and there ``with_holes()`` is empty on
file-read shapes and ``without_holes()`` keeps every row.

**``rectangles`` counts VERTICES, not area, on the receiver's MERGED
shapes.** The merge drops every collinear joint, exactly as the reference
compresses a polygon it constructs -- and so do the booleans and ``sized`` on
the way out. A rectangle written with one extra COLLINEAR vertex therefore
passes ``rectangles()`` (and a square so written passes ``squares()``), and so
does a gap box cut out of a merged via array (the IHP ``V4.b1`` derivation
rests on that). Only a ``raw()`` receiver tests the rows as drawn, where the
extra vertex makes the same row a non-rectangle. ``rectilinear`` is weaker: an
L, a staircase and a cut-line donut all pass it and none of them is a box.

.. _usage-the-same-relations-on-an-edge-layer:

The same relations on an edge layer
-----------------------------------

``to_edges()`` gives an edge layer, and ten of those relations answer for it too,
against either a polygon layer or another edge layer.

.. code-block:: python

   edges = a.to_edges()
   other_edges = b.to_edges()

   edges.interacting(b)      # shares a point with the region
   edges.inside(b)           # no part of the edge lies strictly OUTSIDE b
   edges.outside(b)          # no part of it lies strictly INSIDE b
   edges.not_outside(b)      # some part of it is strictly inside
   edges.in_(other_edges)    # the same edge, endpoint for endpoint and in order

Three things about this differ from the polygon case, and all three are the
reference's behaviour rather than ours:

- **``inside`` and ``outside`` are not complements.** An edge lying exactly ON the
  argument's outline has no part strictly outside AND no part strictly inside, so
  it is both. ``not_inside`` and ``not_outside`` ARE the plain complements.
- **``covering``, ``not_covering``, ``overlapping`` and ``not_overlapping`` are refused.**
  They are area relations and an edge has no area.
- **The receiver is read MERGED, and the answer selects the merged edges.** Two
  abutting halves of one side are one edge here, as the reference reads them,
  so the rows you get back are rows of that merged edge set, not of the layer
  as stored. Only ``in_`` and ``not_in`` compare the rows as stored; call
  ``raw()`` to keep every relation on the rows as drawn. See
  :doc:`hierarchical_merge` for what merged semantics changes.

.. _usage-filtering-edges-by-angle-and-by-length:

Filtering edges by angle and by length
--------------------------------------

.. code-block:: python

   from davinci import ortho, diagonal, diagonal_only, absolute

   edges.with_angle(45)              # EXACTLY 45 degrees
   edges.with_angle(25, 65)          # the half-open window [25, 65)
   edges.with_angle(45, absolute)    # |angle| == 45, so both diagonals
   edges.with_angle(45, True)        # the same thing, as the PDK decks write it
   edges.with_angle(ortho)           # horizontal or vertical
   edges.without_angle(45)           # the complement, over the non-degenerate rows

   edges.with_length(0.5)            # EXACTLY 0.5 um
   edges.with_length(0.5, None)      # at least 0.5 um
   edges.with_length(None, 0.5)      # shorter than 0.5 um -- the max is exclusive
   edges.without_length(0.5)         # the complement

A length is the reference's **rounded integer** in database units -- ``Edge#length``
is ``rounded_distance`` of the root -- and the window tests that integer, so a
45-degree edge of 2 dbu (2.83 long) reads 3 and ``with_length(3, 4)`` in dbu keeps it,
exactly as KLayout does. Davinci forms the same integer with ``isqrt`` and
never a float; an edge of integer length answers the same either way. The
test suite checks the rounded reading against KLayout 0.30.9's stored answers
on 1,857 hand-built edges and 1,034 hand-built edge pairs
(``testing/unit/data/with_length``). The
receiver is read MERGED first, so two abutting 0.5 um halves of one side are
one 1 um edge to ``with_length``; ``raw()`` measures the rows as drawn.

An angle is measured WITHOUT the edge's direction, so the range is ``(-90, 90]`` and
a vertical edge reads ``+90`` whichever way it was written. A single bound is an
EXACT match and two are a half-open window — the same split ``with_area`` makes.
Nothing here forms an angle: the test is a comparison of cross and dot products
between two integer directions, so a 45-degree edge is classified exactly at any
coordinate magnitude. An exact match against an angle with no rational tangent
raises rather than approximating.

**A zero-length edge passes no filter, in either direction.** It satisfies every
angle equality at once, which is not an answer, so it is dropped from ``with_*`` and
from ``without_*`` alike — which means the two halves partition only the rows that
are really edges.

**On a POLYGON receiver, ``with_angle`` is a different command with the same
name: the CORNER filter.** It answers edge PAIRS -- the incoming edge and the
outgoing one at every corner whose angle falls in the window -- and the angle is
the corner's, not an edge's: 180 is a straight continuation, a right-angle convex
corner reads 90 and a concave one 270, so the window runs over the whole circle.
``polygons.with_angle(0, 87)`` is the acute-corner rule the IHP deck
write, and ``polygons.without_angle(0, 87)`` is its complement over the corners
the shape has. The receiver is merged first, as the reference merges it, and a
vertex whose two edges are collinear -- a merge seam, the foot of a hole's cut
line, a zero-width spike's fold -- is not a corner in either half, because the
reference's compressed polygons never contain one. ``absolute`` and the family
words are refused on a polygon, as the reference refuses them.

.. code-block:: python

   a.with_angle(0.0, 87.0)           # the corners sharper than 87 degrees, as edge pairs
   a.with_angle(270.0)               # the concave right angles
   a.without_angle(0.0, 87.0)        # the corners that are NOT acute

.. _usage-clipping-edges-to-a-region-and-taking-their-centres:

Clipping edges to a region, and taking their centres
----------------------------------------------------

``inside`` and ``outside`` keep WHOLE edges. These four CUT each edge at the
region's boundary and return the pieces, so an edge half in and half out
contributes nothing to the first pair and one piece to these.

.. code-block:: python

   edges = a.to_edges()

   edges.inside_part(b)      # the parts STRICTLY inside b
   edges.outside_part(b)     # everything else -- the boundary included
   edges & b                 # the parts inside b OR on its outline
   edges - b                 # the parts strictly outside it

**The boundary is where the four differ, and the reference splits it two
different ways.** An edge lying exactly ON the region's outline is KEPT by ``&``
and by ``outside_part``, and DROPPED by ``-`` and by ``inside_part``. So ``&`` is not
``inside_part``, ``-`` is not ``outside_part``, and neither pair is the other's
complement — although both pairs partition the same cut.

**The pieces are not joined.** An edge laid across a notched region comes back
in THREE pieces, cut at the notch's two vertices as well as at the two
crossings, even where two neighbouring pieces are on the same side. The cut is
the region's vertices plus the proper crossings, and a crossing that does not
land on the grid is rounded exactly as the reference rounds it.

**The argument is merged and the receiver is not.** A region's interior is only
defined once it is merged; the receiver is your own rows (see
:doc:`hierarchical_merge`).

.. code-block:: python

   edges.centers(0, 0.95)    # the middle 95% of each edge
   edges.centers(0, 0.99)    # the middle 99%
   edges.centers(0.1)        # the middle 0.1 um, whatever the edge is

**``centers`` takes a LENGTH first and a FRACTION second** — not two fractions.
The part is ``max(edge_length * fraction, length)`` long, centred on the edge's
midpoint, and ``length`` is in microns like every other dimension here. Both PDK
decks spell it ``centers(0, 0.95)``. One row comes out per row in, always:
``centers(0, 0)`` is the midpoint as a degenerate edge and ``centers(0, 1.0)`` is
the edge itself.

.. seealso::

   KLayout DRC: ``Region#interacting``, ``Region#inside``,
   ``Region#with_area``, ``Edges#with_angle`` and ``Edges#inside_part`` are
   the direct counterparts. :doc:`../commands/relational_selectors` and
   :doc:`../commands/row_filters` are the compact polygon tables;
   :doc:`../commands/edges` covers the edge forms and clipping commands.
