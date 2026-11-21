.. _syntax-2-combining-layers:

Combining layers
================

Two layers become one in two different ways: a **boolean** computes the
coverage both, either or exactly one of them has, and :meth:`~davinci.Layer.join`
merely puts their rows side by side. This page is the table of those
combiners, plus the two commands that change how a layer's rows are read --
:meth:`~davinci.Layer.merged`, the merge itself, and :meth:`~davinci.Layer.raw`,
the escape from merged semantics.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   via = layout.read_layer(19, 0)
   poly = layout.read_layer(30, 0)

The combiners
-------------

.. list-table::
   :header-rows: 1

   * - command
     - answers
   * - :meth:`a.and_(b) <davinci.Layer.and_>` · ``a & b``
     - The polygons covered by **both** layers, or the edges on both.
   * - :meth:`a.not_(b) <davinci.Layer.not_>` · ``a - b``
     - The polygons of ``a`` that ``b`` does not cover.
   * - :meth:`a.or_(b) <davinci.Layer.or_>` · ``a | b``
     - Both layers' coverage, as one layer (see the deep note below).
   * - :meth:`a.xor(b) <davinci.Layer.xor>`
     - The area covered by exactly **one** of the two.
   * - :meth:`a.andnot(b) <davinci.Layer.andnot>`
     - Boolean AND and NOT of one operand pair, as two layers -- one pass, two
       answers, returned as a tuple.
   * - :meth:`a.join(b) <davinci.Layer.join>` · ``a + b``
     - Both layers' rows in one layer, **concatenated and not merged**.
   * - :meth:`a.merged(overlap_count=1) <davinci.Layer.merged>`
     - Merge this layer. **The** merge, and a command in its own right.
   * - :meth:`a.raw() <davinci.Layer.raw>`
     - This layer's rows as produced, to be read **as is** -- the escape from
       merged semantics.

``and``, ``or`` and ``not`` are Python reserved words, so the **operators** are
the surface -- ``a & b``, ``a | b``, ``a - b`` -- and ``and_``, ``or_``,
``not_`` are the named aliases, following ``in_``. There is no ``a.and(b)``: it
is a syntax error, not a naming preference.

The fixture's poly strip crosses two of the five stored metal polygons. The
demo layers are small, so the C++ route answers them on their placed rows
(:doc:`deep_and_flat`): the child cell's metal square is placed six times and
counts six times, and the metal layer reads as ten polygons:

.. doctest::

   >>> (metal1 & poly).size          # what both cover
   2
   >>> (metal1 - poly).size          # metal with the strip cut out
   12
   >>> (metal1 | poly).size          # merged coverage of both
   11
   >>> metal1.xor(poly).size
   17
   >>> both, only = metal1.andnot(poly)
   >>> both.size, only.size
   (2, 12)

.. note::

   **On a hierarchical (deep) operand pair the polygon booleans answer raw.**
   The geometry core answers its pieces as the rows -- kept in their cells
   where the route can prove that, flat otherwise. The coverage is exact, and
   a command that reads merged polygons reads their merged view.

``join`` is not ``or_``
-----------------------

:meth:`~davinci.Layer.join` concatenates rows and computes nothing;
:meth:`~davinci.Layer.or_` unions coverage. Decks compose layers with ``join``
precisely because the merge is not free, and a merge that nobody asked for
shows up as time in a phase that was supposed to measure something else. A
``join`` of two reads the C++ route keeps hierarchical stays
hierarchical, so a boolean after it is answered in the cells rather than on
flattened geometry.

.. doctest::

   >>> metal1.join(metal1).size     # every row twice, overlapping
   20
   >>> (metal1 | metal1).size       # the same ground, merged
   10
   >>> (metal1 + via).size          # + is join
   22

``merged(overlap_count=n)`` keeps only the regions covered at least ``n``
times -- so ``merged()`` is the union and ``merged(2)`` is what two overlapping
shapes have in common. The two vias sit inside the child cell's metal square:

.. doctest::

   >>> metal1.join(via).merged(2).size     # two vias in each of six squares
   12
   >>> metal1.join(metal1).merged(2).size
   10

.. warning::

   **A read layer is never merged; a command reads its receiver merged.** A
   generating command such as :meth:`~davinci.Layer.sized` merges what it
   produces; :meth:`~davinci.Layer.extents`, ``xor``, a deep boolean and
   ``join`` answer raw rows, which the next merged-semantics command merges;
   a *selection* keeps whole merged polygons. A distance check reads its
   receiver merged.
   :doc:`../guide/hierarchical_merge` has the full table.

``raw()`` and what it changes
-----------------------------

A raw layer's rows are read individually by every subsequent command: each one
alone in :meth:`~davinci.Layer.inside`, :meth:`~davinci.Layer.interacting` and
the row filters, each counted, each sized on its own with the results left
unmerged. The state does not travel -- a select, a sizing or a boolean of a raw
layer returns a clean layer. Only :meth:`~davinci.Layer.join` keeps its left
operand's state.

.. doctest::

   >>> metal1.is_raw(), metal1.raw().is_raw()
   (False, True)
   >>> metal1.raw().size
   5

.. warning::

   **A distance check on a raw layer is refused**, because the reference
   measures each raw polygon against itself and the others while this engine
   measures the merged region; the answers would differ rather than merely
   cost more.

   .. doctest::

      >>> metal1.raw().width(0.23)
      Traceback (most recent call last):
      NotImplementedError: width: the receiver is RAW, ...

.. seealso::

   KLayout: ``Region#&`` (``and``), ``Region#-`` (``not``), ``Region#|``
   (``or``), ``Region#^`` (``xor``), ``Region#+`` (``join``), ``Region#merged``
   with its ``min_wc`` overlap count, and ``Region#raw`` /
   ``merged_semantics``. The operator ``^`` is accepted only on the C++
   route's layers; :class:`~davinci.Layer` itself
   does not define it, so spell it :meth:`~davinci.Layer.xor`.

   :doc:`../guide/building_geometry` for the edge booleans (coincidence, not
   area) and the corner modes; :doc:`../guide/hierarchical_merge` for what
   merges its output; :ref:`api-layer` for the signatures.
