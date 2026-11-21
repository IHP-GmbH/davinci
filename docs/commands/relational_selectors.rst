.. _syntax-5-relational-selectors-against-another-layer:

Relational selectors -- against another layer
=============================================

A relational selector keeps the rows of one layer by how they relate to
another: touching it, overlapping it, inside it, covering one of its shapes.
Like a row filter it changes no coordinate and answers a reference into the
receiver -- whole shapes, never a cut piece. This page lists the six relations,
the up to four spellings of each, the count windows, the ``pull_*`` reversal and
the ``if_*`` combinators.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   via = layout.read_layer(19, 0)
   poly = layout.read_layer(30, 0)
   nwell = layout.read_layer(31, 0)

Four spellings of one question
------------------------------

Every relation comes in up to four spellings. They answer the same question and
differ only in what they hand back:

.. list-table::
   :header-rows: 1

   * - spelling
     - returns
   * - :meth:`interacting(b) <davinci.Layer.interacting>`
     - the rows that match
   * - :meth:`not_interacting(b) <davinci.Layer.not_interacting>`
     - the rows that do not
   * - :meth:`select_interacting(b) <davinci.Layer.select_interacting>`
     - the reference's in-place name for ``interacting`` -- a new layer here
   * - :meth:`split_interacting(b) <davinci.Layer.split_interacting>`
     - **both** halves, as a tuple

The fixture's poly strip crosses two of the metal polygons. The demo layers
are small, so the C++ route answers on their placed rows
(:doc:`deep_and_flat`): the metal layer reads as ten polygons, six of them the
child cell's placed square.

.. doctest::

   >>> metal1.interacting(poly).size
   2
   >>> metal1.not_interacting(poly).size    # the other eight, six placed squares among them
   8
   >>> metal1.select_interacting(poly).size
   2
   >>> touching, clear = metal1.split_interacting(poly)
   >>> touching.size, clear.size
   (2, 8)
   >>> touching.lay_type
   'polygon_ref'

The six relations
-----------------

.. list-table::
   :header-rows: 1

   * - relation
     - keeps the rows that …
   * - :meth:`interacting <davinci.Layer.interacting>` / :meth:`not_interacting <davinci.Layer.not_interacting>`
     - share at least one point with ``b``.
   * - :meth:`overlapping <davinci.Layer.overlapping>` / :meth:`not_overlapping <davinci.Layer.not_overlapping>`
     - share non-zero **area** with ``b``.
   * - :meth:`inside <davinci.Layer.inside>` / :meth:`not_inside <davinci.Layer.not_inside>`
     - lie wholly inside ``b``'s region.
   * - :meth:`outside <davinci.Layer.outside>` / :meth:`not_outside <davinci.Layer.not_outside>`
     - lie outside ``b``'s region.
   * - :meth:`covering <davinci.Layer.covering>` / :meth:`not_covering <davinci.Layer.not_covering>`
     - wholly **cover** rows of ``b``.
   * - :meth:`in_ <davinci.Layer.in_>` / :meth:`not_in <davinci.Layer.not_in>`
     - have a ring that **is** one of ``b``'s values.

The ``split_*`` form exists for :meth:`~davinci.Layer.split_interacting`,
:meth:`~davinci.Layer.split_overlapping`, :meth:`~davinci.Layer.split_covering`,
:meth:`~davinci.Layer.split_inside`, :meth:`~davinci.Layer.split_outside`, plus
:meth:`~davinci.Layer.in_and_out` for ``in_`` and
:meth:`~davinci.Layer.inside_outside_part` for the edge command
:meth:`~davinci.Layer.inside_part`. The ``select_*`` form exists for
``interacting``, ``overlapping``, ``inside``, ``outside`` and ``covering`` and
their ``not_`` twins: :meth:`~davinci.Layer.select_interacting`,
:meth:`~davinci.Layer.select_not_interacting`,
:meth:`~davinci.Layer.select_overlapping`,
:meth:`~davinci.Layer.select_not_overlapping`,
:meth:`~davinci.Layer.select_inside`, :meth:`~davinci.Layer.select_not_inside`,
:meth:`~davinci.Layer.select_outside`,
:meth:`~davinci.Layer.select_not_outside`,
:meth:`~davinci.Layer.select_covering` and
:meth:`~davinci.Layer.select_not_covering`.

.. doctest::

   >>> metal1.overlapping(poly).size       # the strip shares area with both
   2
   >>> metal1.inside(nwell).size           # the two bars lie inside the well
   2
   >>> metal1.outside(nwell).size
   8
   >>> nwell.covering(metal1).size         # the well covers at least one metal row
   1
   >>> via.in_(via).size                   # a ring that IS one of the argument's: two vias x six copies
   12

.. note::

   :meth:`~davinci.Layer.outside` is "shares no **area**" -- a touch is still
   outside -- so ``inside`` and ``outside`` are not complements of each other;
   ``not_inside`` and ``not_outside`` are the plain complements. Both sides
   of every relation are read **merged**, as the reference reads them, so a
   relation keeps or drops whole merged polygons; ``in_`` and ``not_in``
   compare merged polygons too. A :meth:`~davinci.Layer.raw` side is read as
   drawn, so ``a.raw().in_(b.raw())`` compares the rows as stored.

Count windows
-------------

:meth:`~davinci.Layer.interacting`, :meth:`~davinci.Layer.not_interacting`,
:meth:`~davinci.Layer.covering` and :meth:`~davinci.Layer.not_covering` take an
optional count window after the operand: ``a.interacting(b, 2)`` for at least
two, ``a.interacting(b, 2, 5)`` for a range. The count is over the argument's
**merged** polygons, as the reference counts: two abutting argument rows count
once, and a :meth:`~davinci.Layer.raw` argument counts each row as drawn.

.. doctest::

   >>> metal1.interacting(poly, 1).size     # at least one partner
   2
   >>> metal1.interacting(poly, 2).size     # at least two: the strip is one polygon
   0

``pull_*`` reverses the direction
---------------------------------

It returns the **other** layer's shapes, not this one's:

.. list-table::
   :header-rows: 1

   * - command
     - returns
   * - :meth:`pull_interacting(b) <davinci.Layer.pull_interacting>`
     - ``b``'s shapes that touch or overlap this layer.
   * - :meth:`pull_overlapping(b) <davinci.Layer.pull_overlapping>`
     - ``b``'s shapes that overlap this layer.
   * - :meth:`pull_inside(b) <davinci.Layer.pull_inside>`
     - ``b``'s shapes lying wholly inside this layer.

.. doctest::

   >>> metal1.pull_interacting(poly).size   # the strip -- poly's shape, not metal's
   1
   >>> metal1.pull_inside(via).size         # both vias of each placed square
   12

``if_all`` / ``if_any`` / ``if_none`` return whole shapes
---------------------------------------------------------

They return whole receiver shapes -- never a cut piece. A condition that is a
selection of the *same* layer combines by row identity; any other result layer
-- a check's edge pairs above all -- is attributed to the receiver's shapes by
contact. A reference to an unrelated owner is refused:

.. doctest::

   >>> small = metal1.with_area(0, 2.0)
   >>> metal1.if_any(metal1.interacting(poly), small).size   # touches the strip OR is small
   8
   >>> metal1.if_all(metal1.interacting(poly), metal1.with_area(0, 12.0)).size
   2
   >>> metal1.if_none(metal1.interacting(poly)).size
   8

:meth:`~davinci.Layer.if_all` keeps the rows every condition selected,
:meth:`~davinci.Layer.if_any` the rows any did, :meth:`~davinci.Layer.if_none`
the rows none did.

.. warning::

   Use these rather than ``&`` when the operands are selections of one layer:
   ``&`` is a **geometric** intersection and will cut.

The same relations on an edge layer
-----------------------------------

An edge layer answers :meth:`~davinci.Layer.interacting`,
:meth:`~davinci.Layer.inside`, :meth:`~davinci.Layer.outside`, their ``not_``
twins and :meth:`~davinci.Layer.in_` against a polygon layer or another edge
layer. Three things differ from the polygon case, all three the reference's:
``inside`` and ``outside`` are **not** complements (an edge lying exactly on
the argument's outline has no part strictly outside *and* no part strictly
inside, so it is both); the area relations ``covering`` and ``overlapping`` are
refused, because an edge has no area; and ``interacting``, ``inside``,
``outside`` and their ``not_`` twins read the receiver **merged**, as the
reference does -- collinear pieces of one direction joined, a repeated edge
counted once, an edge and its reverse cancelled -- and answer the merged edges,
while ``in_`` takes the receiver's rows as they are. ``raw()`` keeps the rows
as they stand.

Against an **edge** argument, which ``inside`` / ``outside`` read merged too,
``inside`` is "lies on one argument edge": two abutting argument edges of one
direction cover what spans both, two of opposite directions do not, and an
argument edge with its reverse covers nothing. ``not_outside`` is "shares a
positive length with an argument edge, or is crossed by one"; a touch -- an end
on the other edge, two ends meeting -- is ``outside``. A lone point (a
zero-length edge the merge keeps) is ``inside`` and ``outside`` when it lies on
an argument edge. Against a polygon a lone point is ``inside`` only when it is
strictly in the interior; on the outline it is ``outside``.

.. note::

   One known difference, for sloped edges only: two sloped edges can cross at a
   point off the grid. The reference counts such a crossing only when the point,
   rounded to the grid, lies within half a unit of both edges, while this
   engine counts every crossing exactly -- so for two 45-degree edges crossing at
   (1.5, 1.5) it answers ``not_outside`` where the reference answers
   ``outside``. A crossing with a horizontal or vertical edge is not affected.

.. doctest::

   >>> edges = metal1.to_edges()
   >>> edges.size
   52
   >>> edges.inside(nwell).size, edges.outside(nwell).size    # 10 + 44 > 52
   (10, 44)
   >>> edges.not_outside(nwell).size
   8
   >>> edges.covering(nwell)
   Traceback (most recent call last):
   TypeError: layer 8/0 is a 'edge' layer, not 'polygon'

.. seealso::

   KLayout: ``Region#interacting``, ``overlapping``, ``inside``, ``outside``,
   ``covering``, ``in`` and their ``not_`` / ``select_`` / ``split_`` forms,
   with the same count windows on ``interacting`` and ``covering`` (KLayout
   also takes one on ``overlapping``; this engine does not);
   ``Region#pull_interacting``,
   ``pull_overlapping``, ``pull_inside``; ``Edges#interacting``, ``inside``,
   ``outside``, ``in``. ``if_all`` / ``if_any`` / ``if_none`` are KLayout's
   DRC-expression operators of the same names, taken here as plain commands.

   :doc:`../guide/selecting_rows` for what a reference is and the edge
   relations in depth; :doc:`row_filters` for selecting by a shape's own
   measurements; :ref:`api-layer` for the signatures.
