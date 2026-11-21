.. _syntax-9-drc-checks:

DRC checks
==========

The checks are the commands a rule is made of: eight distance checks (and
:meth:`~davinci.Layer.sep`, an alias of :meth:`~davinci.Layer.separation`), the
grid check, and :meth:`~davinci.Layer.drc`, the expression form that turns any
of them around. Every one takes its rule value in microns, measures on
:term:`merged semantics` and decides with exact integers. The distance checks
and the grid check answer an :term:`edge pair` layer -- one marker per
violation -- that :meth:`~davinci.Layer.output` writes and :doc:`edge_pairs`
reads back; an ``==`` / ``!=`` expression answers an edge layer, and the
polygon validity check a polygon layer (both below). This
page is the reference for the calls and their options; :ref:`the guide
<usage-the-distance-checks>` explains what the markers mean and how the
reference measures them.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   via = layout.read_layer(19, 0)
   poly = layout.read_layer(30, 0)
   nwell = layout.read_layer(31, 0)

The checks
----------

.. list-table::
   :header-rows: 1

   * - check
     - asks
   * - :meth:`~davinci.Layer.width` ``(d, …)``
     - Edges of **one** polygon facing each other closer than ``d``.
   * - :meth:`~davinci.Layer.space` ``(d, …)``
     - Outside sides facing each other -- intra **and** inter polygon.
   * - :meth:`~davinci.Layer.notch` ``(d, …)``
     - The space check **within one polygon only**. Polygon layers only.
   * - :meth:`~davinci.Layer.isolated` ``(d, …)``
     - The space check between **different** polygons only. Polygon layers only.
   * - :meth:`~davinci.Layer.separation` ``(b, d, …)`` · :meth:`~davinci.Layer.sep`
     - The space check between this layer and another.
   * - :meth:`~davinci.Layer.overlap` ``(b, d, …)``
     - The two-layer width check: this layer must overlap ``b`` by ``d``.
   * - :meth:`~davinci.Layer.enclosing` ``(b, d, …)``
     - This layer must enclose ``b`` by ``d``.
   * - :meth:`~davinci.Layer.enclosed` ``(b, d, …)``
     - This layer must be enclosed **by** ``b`` by ``d``.
   * - :meth:`~davinci.Layer.ongrid` ``(*grid)``
     - One single-point marker per vertex off the grid.
   * - :meth:`~davinci.Layer.drc` ``(expr)``
     - The reference's expression form: any comparison of a check or a length
       against a value -- see :ref:`below <syntax-drc-the-expression-form-and-the-polarity-it-buys>`.

On the demo layout, ``metal1`` holds a neck 0.1 µm wide and two bars 0.2 µm
apart, and each of the six placed copies of the child cell holds a via whose
right-hand enclosure is 0.05 µm:

.. doctest::

   >>> m1 = metal1.merged()
   >>> m1.width(0.23).size            # the neck
   1
   >>> m1.space(0.23).size            # bar A to bar B, 0.2 apart
   1
   >>> m1.space(0.15).size            # ... which passes a 0.15 rule
   0
   >>> m1.isolated(0.23).size         # the same gap, different polygons
   1
   >>> m1.notch(0.23).size            # no polygon faces itself that closely
   0
   >>> m1.enclosing(via.merged(), 0.1).size     # one via per placed copy
   6
   >>> via.merged().enclosed(m1, 0.1).size      # the same six, seen from the via
   6
   >>> m1.separation(nwell, 0.5).size
   2
   >>> m1.width(0.23).lay_type
   'edge_pair'

.. warning::

   **A check reads its receiver merged.** A read layer is never merged, and a
   distance check reads the receiver merged, so a deck that calls
   :meth:`~davinci.Layer.merged` first gets the same answer. A distance check
   on a :meth:`~davinci.Layer.raw` layer is refused rather than answered
   differently from the reference:

   .. doctest::

      >>> metal1.raw().width(0.23)
      Traceback (most recent call last):
      NotImplementedError: width: the receiver is RAW, ...

   Call :meth:`~davinci.Layer.merged` first, which is what a deck rule
   means. See :ref:`the guide <usage-merged-the-one-command-that-merges-and-the-caller-calls-it>`.

Every check takes the **same receiver on an edge layer** --
``m1.to_edges().merged().width(0.5)`` -- except :meth:`~davinci.Layer.notch`,
:meth:`~davinci.Layer.isolated` and :meth:`~davinci.Layer.ongrid`, which the
reference refuses there too:

.. doctest::

   >>> m1.to_edges().merged().width(0.23).size
   1
   >>> m1.to_edges().isolated(0.23)
   Traceback (most recent call last):
   TypeError: isolated requires a polygon layer; ...

:meth:`~davinci.Layer.ongrid` takes its grid in microns -- one grid, or
``(gx, gy)``, ``0`` switching an axis off -- reads the merged corners, and
answers **point** pairs, one per off-grid vertex, so
:meth:`~davinci.Layer.polygons` needs an enlargement to show them:

.. doctest::

   >>> m1.ongrid(0.005).size          # everything sits on a 5 nm grid
   0
   >>> m1.ongrid(1.0).size            # ten vertices are off a 1 um grid
   10
   >>> m1.ongrid(1.0).polygons().size, m1.ongrid(1.0).polygons(0.001).size
   (0, 10)

.. note::

   **No float decides a marker.** A rule value is converted to
   :term:`database units <database unit>` once, from its printed digits, and
   the distance between two edges is rounded to a database unit before it is
   compared -- two edges 499.6 units apart pass a 500-unit rule, as they do in
   the reference. The arithmetic is exact and therefore bounded: a rule past
   2\ :sup:`30` database units is refused instead of being computed with less
   precision:

   .. doctest::

      >>> m1.width(2.0 ** 31)
      Traceback (most recent call last):
      OverflowError: width: a distance of 2147483648000 dbu is past the 2**30 dbu ...

.. _syntax-the-options:

The options
-----------

The options share one syntax, **keyword and positional-marker form**: the
markers are module-level names (:doc:`/api/options`) passed after the rule value
in any order. Which apply depends on the check and the receiver: ``props_eq`` /
``props_ne`` are not available on ``width`` and ``notch``; an edge receiver takes
no property constraint, no explicit shielding, no ``negative`` and no rectangle
filter; ``negative`` cannot be combined with a property constraint; the rectangle
filters apply only to a polygon receiver's ``width``, ``space``,
``separation``, ``overlap``, ``enclosing`` and ``enclosed``. A combination
that does not apply is refused.
:data:`~davinci.foreign` is not an option: it takes the partner's place,
``layer.separation(davinci.foreign, d)``, and compares each polygon with the
receiver's other polygons.

.. list-table::
   :header-rows: 1

   * - option
     - effect
   * - :data:`~davinci.euclidian` (:data:`~davinci.euclidean`)
     - Straight-line distance. **The default.**
   * - :data:`~davinci.square`
     - Square metric -- the larger of the x and y distances.
   * - :data:`~davinci.projection`
     - Projected distance only.
   * - :func:`~davinci.angle_limit` ``(deg)``
     - Ignore corners past this angle (90 by default).
   * - :data:`~davinci.projecting`, :func:`~davinci.projection_limits` ``(…)``
     - Require the projected overlap to fall in a range.
   * - :data:`~davinci.whole_edges`
     - Report whole edges rather than the overlapping part.
   * - :data:`~davinci.shielded` / :data:`~davinci.transparent`
     - Whether intervening material blocks a measurement. ``shielded`` is the default.
   * - :data:`~davinci.without_touching_corners`
     - Drop markers that only touch at a corner.
   * - :data:`~davinci.without_touching_edges`
     - Drop markers that only touch along an edge.
   * - :data:`~davinci.negative`
     - Return the complement -- what passes rather than what fails.
   * - :data:`~davinci.props_eq` / :data:`~davinci.props_ne` / :data:`~davinci.props_copy`
     - Constrain or carry the shapes' computed properties (their nets).
   * - :data:`~davinci.one_side_allowed`, :data:`~davinci.two_sides_allowed`,
       :data:`~davinci.two_connected_sides_allowed`,
       :data:`~davinci.two_opposite_sides_allowed`,
       :data:`~davinci.three_sides_allowed`, :data:`~davinci.four_sides_allowed`
     - The rectangle error filter -- see :ref:`below <syntax-the-rectangle-error-filter>`.

Both spellings work throughout, and ``projecting`` supports comparison syntax
including the chained form:

.. doctest::

   >>> from davinci import square, whole_edges, transparent, projecting
   >>> from davinci import angle_limit, projection_limits, negative
   >>> m1.space(0.23, square, whole_edges).size
   1
   >>> m1.space(0.23, metric=square, whole_edges=True).size    # the keyword form
   1
   >>> m1.space(0.23, transparent).size                          # no shielding
   1
   >>> m1.space(0.23, projection_limits(5.0, None)).size         # projecting >= 5 um
   1
   >>> m1.space(0.23, projecting >= 5.0).size                    # the same, spelled the reference's way
   1
   >>> m1.space(0.23, 0.1 <= projecting < 20.0).size             # the chained form
   1
   >>> m1.space(0.23, angle_limit(180)).size                     # corners count too
   9
   >>> m1.width(0.23, negative).size                             # where the width is fine
   50

The property constraints need a receiver that carries nets, and say so when
it does not:

.. doctest::

   >>> m1.space(0.23, davinci.props_eq)
   Traceback (most recent call last):
   TypeError: space: davinci.props_eq needs net-carrying receivers, ...

See :doc:`connectivity_antenna` for the layer that does.

.. _syntax-drc--the-expression-form-and-the-polarity-it-buys:
.. _syntax-drc-the-expression-form-and-the-polarity-it-buys:

``drc(...)`` -- the expression form, and the polarity it buys
-------------------------------------------------------------

``a.width(0.5)`` reports where the width is **below** 0.5. The reference's
universal ``drc`` function lets you ask the other questions, and
:meth:`~davinci.Layer.drc` is here for the check and length expressions
(:doc:`/api/expressions`):

.. doctest::

   >>> m1.drc(davinci.width < 0.23).size          # the check itself: edge PAIRS
   1
   >>> m1.drc(davinci.width < 0.23).lay_type
   'edge_pair'
   >>> exactly = m1.drc(davinci.width == 1.0)      # where the width is EXACTLY 1 um
   >>> exactly.size, exactly.lay_type              # ... an EDGE layer
   (42, 'edge')
   >>> m1.drc(davinci.width != 1.0).size            # both sides, edges
   20
   >>> m1.drc(davinci.space > 0.1).size
   52
   >>> m1.drc(davinci.enclosing(via.merged(), davinci.projection) < 0.1).size
   6
   >>> m1.drc(davinci.length > 5.0).size            # the length FILTER over the edges
   4

.. list-table::
   :header-rows: 1

   * - operator
     - answers
   * - ``<`` ``<=`` ``>`` ``>=``
     - an **edge-pair** layer, like the check itself
   * - ``==`` ``!=``
     - an **edge** layer -- these are a difference and a union of **edges**, not of pairs

The receiver must be polygons; the reference refuses an edge receiver here too,
because the whole form is a compound-region operation. The PDK decks spell
the same call as ``a.width(0.5, filtering_option="==")``, and the two are one
code path:

.. doctest::

   >>> m1.width(1.0, filtering_option="==").size
   42

**What is not here:** the reference's ``drc`` also takes shape and boolean
expressions -- ``if_any``, ``interacting``, ``&`` and ``|`` over expression
nodes. No rule in the PDK decks writes one, and each is a second
machine, so a node this does not recognise is refused by name rather than
approximated. A deck is Python: :meth:`~davinci.Layer.if_any` and the
selectors of :doc:`relational_selectors` express the same thing as ordinary
calls.

.. _syntax-the-rectangle-error-filter:

The rectangle error filter
--------------------------

How the reference states endcap rules -- *at a metal corner at least one side
must be treated as an endcap*. A receiver polygon that is a **box** has its
markers waived when the sides they sit on form an allowed configuration: under
the endcap value on one side alone, or on two opposite sides, is clean; on two
**adjacent** sides is a corner and is reported.

.. code-block:: python

   via.enclosed(m1, 0.05, davinci.projection, davinci.whole_edges,
                davinci.one_side_allowed, davinci.two_opposite_sides_allowed)

A marker counts for a side only when its first edge **is** that whole side, so
pass :data:`~davinci.whole_edges` or a partial marker counts for nothing and
survives. A receiver that is not a box is not filtered, and the waiver is per
polygon. Available on :meth:`~davinci.Layer.width`,
:meth:`~davinci.Layer.space`, :meth:`~davinci.Layer.separation`,
:meth:`~davinci.Layer.overlap`, :meth:`~davinci.Layer.enclosing` and
:meth:`~davinci.Layer.enclosed` (``width`` and ``space`` match the first edge
to a side the same way); refused on :meth:`~davinci.Layer.isolated` and
:meth:`~davinci.Layer.notch` (the reference's isolated form was measured
malformed and is not copied).

.. note::

   The filter runs on a :term:`deep` receiver too -- the demo's vias live in a
   placed cell. The waiver is decided once per cell context and holds in every
   placed copy that keeps the via a box (any placement turned by a multiple of
   90 degrees); see :doc:`deep_and_flat`. Each of the six vias is under 0.1 µm
   on its right-hand side only, so ``one_side_allowed`` waives all six:

   .. doctest::

      >>> via.merged().enclosed(m1, 0.1, davinci.projection, davinci.whole_edges).size
      6
      >>> via.merged().enclosed(m1, 0.1, davinci.projection, davinci.whole_edges,
      ...                       davinci.one_side_allowed).size
      0

   The ``==`` expression form with a filter runs on the C++ route, on a deep
   receiver too.

.. _syntax-strange-polygon-check:

The self-intersection check
---------------------------

:meth:`~davinci.Layer.strange_polygon_check` ``()`` takes no argument and
answers a polygon marker layer computed from each **raw** polygon alone, before
any merge and regardless of merged semantics. With ``w`` the polygon's winding
number away from its edges: where both positive and negative winding regions
exist (a figure eight), the markers cover its whole nonzero-winding area, both
lobes; otherwise the markers are exactly where ``w > 1``. A rectangle, a
concave polygon or a keyhole donut gives no marker. A polygon receiver only;
the C++ implementation answers it, and in a hierarchy each
cell's polygons are checked once and the markers sit in that cell.

.. code-block:: python

   metal1.strange_polygon_check().output("self_intersections")

Checked on the 1.3.1 build with three drawn polygons: a 2 x 2 µm bow tie gave
two markers (its two 1 µm² lobes), a ring drawn to wind twice over a 2 x 2 µm
square gave one 4 µm² marker, and a plain rectangle gave none.

.. seealso::

   KLayout DRC: ``Region#width``, ``Region#space``, ``Region#notch``,
   ``Region#isolated``, ``Region#separation``, ``Region#overlap``,
   ``Region#enclosing``, ``Region#enclosed``, ``Region#ongrid`` and the
   universal ``DRC#drc``. Same names, same options, same rounding; the
   documented differences are that a check on a ``raw`` layer is refused
   rather than measured per polygon, that the rectangle error filter is not
   taken on ``isolated`` / ``notch``, and that ``props_copy`` needs a
   net-carrying receiver, from :meth:`~davinci.Connectivity.nets`.
   ``negative`` on an edge receiver is
   refused, as the reference refuses it.

   :ref:`usage-the-distance-checks` -- what a marker is and how the reference
   measures it; :ref:`usage-from-pairs-to-polygons-and-edges` -- turning the
   answer into polygons and edges; :doc:`edge_pairs` -- reading the pairs;
   :doc:`/api/options` and :doc:`/api/expressions` -- every marker and
   expression object.
