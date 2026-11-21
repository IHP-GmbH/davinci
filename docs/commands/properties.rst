.. _syntax-12-properties:

Properties
==========

A property is a named value a command attaches to a row -- a computed
annotation, not a GDS ``PROPATTR`` record. :meth:`~davinci.Layer.evaluate`
writes them from a program in the reference's expression notation,
:meth:`~davinci.Layer.selected_if` reads them back as a selection, and the
remaining commands rename, drop or join them. This page is the reference for
those calls; :ref:`the guide <usage-properties-evaluate-selected-if-merged-props-evaluate-nets>`
explains the expression language and the per-net form.

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)

**These are computed annotations, not GDS ``PROPATTR``.** Nothing here reads or
writes the layout's own property records; nothing a file was read into carries
any property until a command puts one there.

.. list-table::
   :header-rows: 1

   * - command
     - does
   * - :attr:`~davinci.Layer.props`
     - The user property columns this layer carries, as a dict of lists.
       **A property**, no parentheses.
   * - :meth:`~davinci.Layer.evaluate` ``(expression, variables=None, keep_properties=False)``
     - Run an expression over every row for what it writes -- **in place** on
       the receiver, and returned.
   * - :meth:`~davinci.Layer.selected_if` ``(expression, variables=None)`` · :meth:`~davinci.Layer.select_if`
     - The rows an expression is true of.
   * - :meth:`~davinci.Layer.split_if` ``(expression, variables=None)``
     - Both halves, as the documented tuple (true, false).
   * - :meth:`~davinci.Layer.select_props` ``(*keys)``
     - A new layer keeping only the named property columns.
   * - :meth:`~davinci.Layer.map_props` ``(mapping)``
     - A new layer with property keys remapped; others dropped.
   * - :meth:`~davinci.Layer.remove_props` ``()``
     - A new layer with every property removed.
   * - :meth:`~davinci.Layer.merged_props` ``(overlap_count=1)`` · :meth:`~davinci.Layer.merge_props`
     - Merge, joining the properties of what merged (the maximum per name).

.. doctest::

   >>> metal1.props                                   # a read layer carries none
   {}
   >>> measured = metal1.evaluate("put('ar', shape.area)")
   >>> measured.props                                 # square microns, one per row
   {'ar': [1.0, 2.1, 3.0, 10.0, 8.0]}
   >>> metal1.props                                   # evaluate wrote IN PLACE
   {'ar': [1.0, 2.1, 3.0, 10.0, 8.0]}
   >>> big = measured.selected_if("value('ar') > 5.0")
   >>> big.size, big.props                            # the kept rows keep their values
   (2, {'ar': [10.0, 8.0]})
   >>> measured.selected_if("ar > 5.0").size          # the bare-name shortcut
   2
   >>> [half.size for half in measured.split_if("value('ar') > 5.0")]
   [2, 8]
   >>> measured.map_props({"ar": "area_um2"}).props
   {'area_um2': [2.1, 3.0, 10.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}
   >>> measured.evaluate("put('p', shape.perimeter)", keep_properties=True).props
   {'ar': [1.0, 2.1, 3.0, 10.0, 8.0], 'p': [4.0, 9.8, 12.0, 22.0, 21.6]}
   >>> measured.select_props("ar").props
   {'ar': [2.1, 3.0, 10.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}
   >>> measured.remove_props().props
   {}

``metal1`` is hierarchical: its 1.0 µm² row is drawn once in a child cell that
is placed six times. :meth:`~davinci.Layer.evaluate` writes one value per
**stored** row (five). The demo layer is small, so the C++ route answers
:meth:`~davinci.Layer.split_if`,
:meth:`~davinci.Layer.map_props` and :meth:`~davinci.Layer.select_props` on
its **placed** rows, the top cell's rows first: ten rows, the six copies of
the child's row each carrying its value. The two rows above 5.0 µm² are drawn in
the top cell, so :meth:`~davinci.Layer.selected_if` keeps two either way.

The expression notation is the reference's, and :mod:`davinci.expressions`
documents exactly what is supported (:doc:`/api/expressions`). Everything
outside that closed list raises rather than being approximated:

.. doctest::

   >>> metal1.evaluate("put('x', frobnicate(3))")
   Traceback (most recent call last):
   davinci.expressions.ExpressionError: frobnicate() is not part of the expression language ...

A ``scales(...)``, ``aniso(...)`` or ``aniso_and_scales(...)`` wrapper is
accepted and ignored -- the expression runs over every row's own measurements,
so there are no cell variants for the hint to form:

.. doctest::

   >>> metal1.evaluate("scales(\"put('ar', shape.area)\")").props
   {'ar': [1.0, 2.1, 3.0, 10.0, 8.0]}

.. note::

   **Values are in microns**, computed from an exact integer and divided once.
   An absent property is NaN, which is the reference's answer too: ``==``
   and the orderings compare **false** and ``!=`` compares true (on the demo
   layer, ``value('nope') < 1`` keeps none of the five rows and
   ``value('nope') != 1`` keeps all five).

.. tip::

   **Aggregates need no command.** KLayout needs ``area_sum``,
   ``perimeter_sum`` and ``length_sum`` because its expressions are
   declarative. A Davinci deck is Python, so ``if layer.area() >= x:`` is
   ordinary control flow over the scalars of :doc:`measurements`.

.. seealso::

   KLayout DRC: ``DRC#evaluate``, ``DRC#selected_if``, ``DRC#split_if``,
   ``Layer#select_props``, ``Layer#map_props``, ``Layer#remove_props``,
   ``Layer#merged_props``. Same notation; the transformation-variant hints are
   accepted and ignored.

   :ref:`usage-properties-evaluate-selected-if-merged-props-evaluate-nets` --
   the language and the per-net form; :doc:`connectivity_antenna` --
   ``evaluate_nets``; :doc:`/api/expressions` -- the closed list of what the
   language supports.
