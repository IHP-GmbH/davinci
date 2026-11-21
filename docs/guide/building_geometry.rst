.. _usage-6-building-geometry:

Building geometry
=================

The earlier chapters answer questions *about* a layer. This chapter is about
the commands that make a **new** one -- the booleans, the concatenation,
sizing, extents, holes, corners and the edge extrusions: what each produces,
which of them merge their answer, and why :meth:`~davinci.Layer.join` is not
:meth:`~davinci.Layer.or_`. The result of every one owns its coordinates,
registers at birth with a fresh id, and is an ordinary polygon (or edge)
:class:`~davinci.Layer` in every way -- the same accessors, the same filters,
the same report path.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   poly = layout.read_layer(30, 0)
   nwell = layout.read_layer(31, 0)
   via = layout.read_layer(19, 0)
   touching = davinci.Layout("merge.gds").read_layer(8, 0)

The commands
------------

The booleans, the concatenation and the shape builders, on two layers of the
example layout -- ``metal1`` (five stored polygons: a square in a child cell
placed six times, two long bars, a shape with a narrow neck and a donut) and
``poly`` (a strip crossing both bars, a lone square and a triangle). The counts
are the C++ route's, which answers in the top cell, where the six placed
squares are six rows -- ``metal1`` reads as ten polygons there:

.. doctest::

   >>> (metal1 & poly).size          # intersection: the strip crosses two bars
   2
   >>> (metal1 - poly).size          # difference: each crossed bar is cut in two
   12
   >>> (metal1 | poly).size          # merging union: bars, strip and overlap become one
   11
   >>> metal1.xor(poly).size         # covered by exactly one of the two
   17
   >>> metal1.join(poly).size        # concatenation: 10 + 3 rows, nothing merged
   13

The same five, as the named aliases and the shape builders:

.. code-block:: python

   a & b            # intersection            a.and_(b)
   a - b            # difference              a.not_(b)
   a | b            # merging union           a.or_(b)
   a.xor(b)         # exclusive or
   a.join(b)        # CONCATENATION -- not merged, not deduplicated; a + b
   a.andnot(b)      # (a & b, a - b) in one pass, as a tuple

   a.sized(0.5)                      # grow by 0.5 um, square corners
   a.sized(-0.3)                     # shrink
   a.sized(0.5, 0.25)                # x and y by different amounts
   a.sized(0.5, octagon_limit)       # a corner mode, imported from davinci

   a.extents()      # one bounding box per object, as a layer
   a.holes()        # the holes inside the polygons, as polygons
   a.corners(-90.0) # 2x2 dbu markers on the convex corners
   a.middle()       # a 2x2 dbu marker on each row's bounding-box CENTRE

   e = a.to_edges()
   e.extended(0, 0, 0.5, 0.5)   # each edge extruded: begin, end, outside, inside
   e.extended(inside=0.5)       # the same four, by name
   e.extended_in(0.5)           # exactly extended(0, 0, 0, d)
   e.join(f)                    # edges concatenated
   e | f                        # edges merged, coincident parts collapsed
   e & f                        # the parts of e's edges COINCIDENT with f's
   e - f                        # the parts of e's edges on NONE of f's

On the example layer the shape builders answer:

.. doctest::

   >>> metal1.extents().size         # one box per merged polygon
   5
   >>> metal1.holes().size           # the donut's hole, as a polygon
   1
   >>> print(metal1.holes().area())  # 1 x 1 um, exactly
   1
   >>> metal1.corners(-90.0).size    # convex right angles
   24
   >>> metal1.corners(90.0).size     # concave ones: the hole's four, the neck's four
   8

.. note::

   **and, or and not are Python reserved words**, so the operators are the
   surface -- ``a & b``, ``a | b``, ``a - b`` -- and :meth:`~davinci.Layer.and_`,
   :meth:`~davinci.Layer.or_`, :meth:`~davinci.Layer.not_` are the named
   aliases, following :meth:`~davinci.Layer.in_`. There is no ``a.and(b)``: it
   is a ``SyntaxError``, not a naming preference. Write the exclusive or as
   :meth:`~davinci.Layer.xor`; ``a + b`` is :meth:`~davinci.Layer.join`, the reference's ``Region#+``.

Where these run
---------------

On a CPU run and on a GPU run alike, the
booleans, :meth:`~davinci.Layer.join`, :meth:`~davinci.Layer.sized`,
:meth:`~davinci.Layer.holes`, :meth:`~davinci.Layer.to_edges`,
:meth:`~davinci.Layer.polygons`, ``extents``, ``middle``, ``corners``, the
``extended`` family, ``hulls``, ``smoothed``, ``rounded_corners`` and the
transforms are answered by the geometry core in ``davinci._kernel`` (the
C++ route). :doc:`../internals/cpp_route` lists what the C++ route takes.

``join`` is not ``or``
----------------------

:meth:`~davinci.Layer.join` concatenates rows and leaves them overlapping;
:meth:`~davinci.Layer.or_` merges them. ``a.join(a)`` has twice the rows of
``a``, and ``a | a`` has the merged rows of ``a``. Both cover the same ground,
so only a **count** or a raw area shows the difference -- which is exactly why
they are two commands:

.. doctest::

   >>> metal1.join(metal1).size, (metal1 | metal1).size
   (20, 10)
   >>> metal1.join(poly).count(), (metal1 | poly).count()
   (13, 11)
   >>> print(metal1.join(poly).area(), (metal1 | poly).area())
   30.96 30.96

(:meth:`~davinci.Layer.count` is the number of objects in the flat
projection, so ``join`` shows every stored copy while ``or`` shows the merged
result; the area is the covered area either way.)

.. tip::

   Decks compose layers with ``join`` precisely because the merge is not free.
   A merge nobody asked for shows up as time in a phase that was supposed to
   measure something else.

Edge booleans are about coincidence
-----------------------------------

On two edge layers the three booleans are about **coincidence, not area**.
Two edges that merely cross contribute nothing; what ``e & f`` keeps is the
parts of ``e``'s edges that lie *on* ``f``'s edges, and ``e - f`` the parts that
lie on none of them -- KLayout's ``Edges#&`` and ``Edges#-``, replayed exactly.
Three facts decide every answer:

- **Each operand is wound on its own first.** Two coincident edges of *one*
  operand running opposite ways cancel and neither reaches the operator -- the
  raw edges of two abutting boxes hold their shared wall twice, and
  ``(box1 + box2).to_edges() & other`` finds nothing on that wall. Three
  copies net to one and survive. Calling :meth:`~davinci.Layer.merged` on an
  operand first changes nothing.
- **Between the operands direction is not compared.** An edge of ``f`` running
  the other way along an edge of ``e`` is coincident all the same, which is
  what ``comp.not(poly).edges & tgate.edges`` relies on: the gate's edge and the
  source/drain's edge share a line with material on opposite sides.
- **The answer runs the receiver's way.** ``e & f`` and ``f & e`` cover the same
  points with opposite directions; ``e | f`` is a fresh merged collection with a
  direction of its own.

On the C++ route ``e & f``, ``e - f``, ``e | f`` and ``e.xor(f)`` on two edge
layers are answered in C++ with these same semantics; compare answers as sets
rather than by row position.

No edge of ``poly`` lies on an edge of ``metal1`` in the example layout, so the
intersection is empty and the difference is the receiver whole:

.. doctest::

   >>> e, f = metal1.to_edges(), poly.to_edges()
   >>> e.size, f.size
   (52, 11)
   >>> (e & f).size, (e - f).size
   (0, 52)
   >>> (e | f).size == e.join(f).size     # nothing coincides, so the union collapses nothing
   True

``edges & region`` is a different command again -- edge **clipping**, the
parts of the edges inside the region (see
:ref:`usage-clipping-edges-to-a-region-and-taking-their-centres`) -- and a
polygon receiver with an edge operand is refused with a ``TypeError`` rather
than guessed at:

.. doctest::

   >>> (e & nwell).size
   10
   >>> metal1 & e
   Traceback (most recent call last):
   TypeError: ...

The corner modes of ``sized``
-----------------------------

.. testcode::

   from davinci import diamond_limit, octagon_limit, square_limit
   from davinci import acute_limit, no_limit
   grown = metal1.sized(0.2, "square_limit")      # the string spelling works too

**The corner modes are miter caps.** Each offset edge's foot is extended by
``d * tan(theta / 2)`` before the two are joined, where theta is the mode's
bend angle: :data:`~davinci.diamond_limit` 0 degrees,
:data:`~davinci.octagon_limit` 45, :data:`~davinci.square_limit` 90 (the
default), :data:`~davinci.acute_limit` 135, and :data:`~davinci.no_limit`. A
corner whose full miter needs less than that lands on the miter point; one
that needs more is cut at the cap. The modes act on the side the offset
*opens* -- a convex corner under growth, a concave one under a shrink; on the
side it closes there is no mode to choose. On one 10 x 1 um bar:

.. doctest::

   >>> bar = metal1.select([3])                       # the first long bar alone
   >>> bar.sized(0.5, davinci.square_limit).sizes     # the full miter: still a box
   array([4])
   >>> bar.sized(0.5, davinci.diamond_limit).sizes    # every corner cut flat
   array([8])

**A shrink keeps what the offset leaves.** A feature thinner than twice an
inward offset is consumed -- a 4 um square offset by -5 um is nothing, and so
is a 1 um line under ``sized(-0.6)`` -- and a feature that is *part* of a
shape is consumed on its own: a U whose base is thinner than twice the offset
comes back as its two arms, a plate with a slit as the cores on either side of
it, a dumbbell as its two heads. The example layer's neck is two 1 um squares
joined by a 0.1 um bridge, so a shrink of 0.06 um dissolves the bridge and the
shape comes back as its two heads, one row more than went in; a shrink of
0.3 um also closes the donut, whose 1 um hole grows past its 2 um outline:

.. doctest::

   >>> metal1.size, metal1.sized(-0.06).size, metal1.sized(-0.3).size
   (5, 11, 10)

That is the reference's answer: a shrink that pinches a shape apart splits
it, and a hole that grows past its outline closes.
``(metal - slit).sized(-15).sized(15)`` and ``vias.sized(+d).sized(-d)``
therefore mean what the decks that write them mean. The geometry core's sizer
answers, on CPU and GPU runs alike.

.. note::

   **Growing sloped shapes is not yet KLayout's answer in every case.** In
   the 1.3.0 comparison of 108 random scenes, ``sized`` on sloped shapes
   differed from KLayout 0.30.9 in 42; rectilinear shapes matched in every
   scene. 1.3.1 does not change sizing, so it remains a known issue (see the
   changelog).

**Offsets of mixed signs take one sign.** ``sized(dx, dy)`` with one offset
positive and one negative is answered as the reference answers it: both
magnitudes are kept and both take the sign of the larger one, a tie
shrinking -- ``sized(-0.08, 0.02)`` is ``sized(-0.08, -0.02)``.

**Neither ``middle`` nor ``extents`` merges its output.** That is measured,
not chosen: nineteen edges give the reference nineteen ``middle`` markers even
where four of them overlap, and an L with a square in its notch gives two
``extents`` boxes, one inside the other. One marker or box per row is also
what the commands are for -- a deck measuring a pad pitch needs both pads. The
next command that reads the answer merges it, as the reference's would.

Merged semantics, and the escape from it
----------------------------------------

.. warning::

   **A read is never merged; a command reads its receiver merged.** ``and``,
   ``not``, ``or``, ``sized``, ``holes``, ``extents`` and ``corners`` all merge
   the receiver first, and ``join`` does not. What comes out differs by
   command: the booleans, ``sized`` and ``corners`` answer merged, while
   ``holes``, ``extents``, ``middle`` and ``extended`` answer one row per
   object, unmerged. It is not a formality -- a merge **changes the vertex set**, which is
   why ``corners`` on ten stored rings can report seven concave corners and
   not the six the stored vertices have. See :ref:`the merge chapter
   <usage-merged-the-one-command-that-merges-and-the-caller-calls-it>` for
   which commands merge their output.

:meth:`~davinci.Layer.raw` **is the escape from merged semantics, and it is
the reference's.** A command that generates polygons merges its answer on
the way out, so two ``space`` markers meeting at a corner become one polygon
once ``polygons(0.001)`` has enlarged them -- and one polygon straddling a
boundary is ``inside`` nothing, where each marker alone might be. ``raw()``
hands back the rows as the command computed them, before that merge, and
every command then reads them **as is**: each row alone in ``inside``,
``interacting`` and the row filters, each counted, each sized on its own with
the results left unmerged, its own corners in ``corners`` and ``with_angle``.
That is ``merged_semantics = false`` in the reference, measured on it command
by command, and it is what one GF180 rule writes:

.. code-block:: python

   markers = nets.space(20, prop_constraint=props_ne, transparent=True).polygons(0.001)
   markers.raw().inside(nat)         # each marker alone: the one nat contains
   markers.inside(nat)               # the merged L straddles nat's edge: nothing

On a layer nobody post-merged -- a read layer, a ``join``, a boolean's result
-- ``raw()`` is a reference over all of its rows, flagged. The state does not
travel: a select, a sizing or a boolean of a raw layer is a clean layer holding
the rows the raw operation produced, exactly as the reference's results come
back clean; only ``join`` keeps its left operand's state, as ``+`` does there.

.. warning::

   **A distance check on a raw layer is refused.** The reference measures each
   raw polygon against itself and the others, inner edges and cut lines
   included, and this engine measures the merged region, so the answer would
   differ rather than merely cost more:

   .. doctest::

      >>> metal1.raw().is_raw(), metal1.is_raw()
      (True, False)
      >>> metal1.raw().width(0.23)
      Traceback (most recent call last):
      NotImplementedError: width: the receiver is RAW ...

Where raw rows differ from merged ones is easiest to see on a layout whose
shapes touch. In the second example layout two rectangles of one cell overlap
and a top-level bridge joins two of its placements, so the raw edges carry
the walls between the overlapping rectangles and the merged boundary does
not. Raw conversion projects the drawn rings into the top frame without
merging: the fixture's 17 placed rectangles give 68 edges.

.. doctest::

   >>> touching.size, touching.count()               # 5 stored rows, 17 placed
   (5, 17)
   >>> touching.raw().to_edges().size                # 17 placed rectangles, four edges each
   68
   >>> touching.to_edges().size                      # the merged boundaries: walls gone
   40

A generated layer is indistinguishable from a read one
------------------------------------------------------

Same ragged vertex stream, same per-polygon columns, holes written the same
way -- one outline with a cut line back to the outer boundary -- and the same
clockwise winding. That is what lets a boolean's result be a boolean's
operand, and what lets it go into the report like anything else:

.. testcode::

   metal = (metal1 | poly).sized(0.15) - nwell
   print(metal.size, metal.lay_type, metal.is_ref)
   print(metal.area(), metal.bbox)

   rep = report("example.lyrdb", layout, "generated geometry")
   print(metal.output("M1.5", "metal outside the well, grown 0.15 um"))
   rep.save()

.. testoutput::

   10 polygon False
   21.011272 (-0.15,-3.15;23.212,6.15)
   10

.. note::

   **Rule values are microns**, converted once from their printed digits and
   rounded half away from zero -- never through a float. ``sized(0.15)`` at a
   1 nm database unit is an offset of exactly 150 dbu.

.. seealso::

   :doc:`../commands/combining_layers` and :doc:`../commands/sizing_transforms`
      Every option of these commands, in reference form.
   :doc:`hierarchical_merge` and :doc:`flattening`
      Which commands merge their output, and how a command chooses the deep
      or the flat route.
   :doc:`../api/layer`
      The signatures: :meth:`~davinci.Layer.and_`, :meth:`~davinci.Layer.sized`,
      :meth:`~davinci.Layer.extents`, :meth:`~davinci.Layer.holes`,
      :meth:`~davinci.Layer.corners`, :meth:`~davinci.Layer.extended`.
   KLayout
      ``Region#&``, ``Region#-``, ``Region#|``, ``Region#^``, ``Region#+``
      (``join``), ``Region#sized`` with the same five corner modes,
      ``Region#extents``, ``Region#holes``, ``Region#corners``,
      ``Region#middle``, ``Edges#extended``, ``Edges#&`` / ``Edges#-``. Davinci
      keeps the semantics, including ``merged_semantics = false`` as ``raw()``;
      the one deliberate difference is upstream of these commands -- a read
      layer is never merged (KLayout's ``input`` is), so the caller merges.
