Properties
==========

A property is a named value a command attached to a row -- an area an
expression computed, a net id, a density window's measurements. Nothing a
file was read into carries any; commands put them there, other commands read
them, and a report can write them beside the marker. This page is the short
tour of that machinery; the full treatment, with the expression language, is
:ref:`usage-properties` in :doc:`labels`.

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)

What a property is
------------------

Properties are **computed annotations, not GDS ``PROPATTR`` records**.
Nothing here reads or writes the layout's own property records; a property
exists only inside a run, on the rows of the layer that computed it, and
follows those rows through every select.

Four producers write them:

- :meth:`~davinci.Layer.evaluate` runs a program over every row of one layer;
- :func:`davinci.evaluate_nets` runs a program once per **net** and stamps
  the answer on the net's rows;
- :meth:`~davinci.Connectivity.antenna_check` stamps each violating net's
  antenna numbers on its marker rows (:doc:`connectivity_and_antenna`);
- :meth:`~davinci.Layer.with_density` attaches each window's measurements
  (:doc:`density`).

Two consumers read them: :meth:`~davinci.Layer.selected_if` (also spelled
:meth:`~davinci.Layer.select_if`) keeps the rows a predicate holds for and
:meth:`~davinci.Layer.split_if` returns ``(kept, rejected)``, a skipped row on the
rejected side; and
:meth:`~davinci.Layer.output` can write a string column as the marker's text
(:doc:`report`). Net identity is related but separate: it lives in the
:attr:`~davinci.Layer.net_ids` column that :meth:`~davinci.Connectivity.nets`
sets, and the check options :data:`~davinci.props_eq` /
:data:`~davinci.props_ne` read that column (:doc:`connectivity_and_antenna`).

Writing, reading, reshaping
---------------------------

.. doctest::

   >>> measured = metal1.evaluate("put('ar', shape.area); put('w', shape.bbox.width)")
   >>> sorted(measured.props)
   ['ar', 'w']
   >>> measured.props["ar"]
   [1.0, 2.1, 3.0, 10.0, 8.0]
   >>> wide = measured.selected_if("value('w') >= 10.0")
   >>> wide.size, wide.props["ar"]
   (2, [10.0, 8.0])

The reshaping commands below return a **new layer** and leave their input
unchanged. This differs from :meth:`~davinci.Layer.evaluate`, which writes the
property columns on its receiver and returns that same receiver -- or, when the
program ``skip``\ s rows, a reference over the rows it kept. By default
(``keep_properties=False``) ``evaluate`` first drops the properties the rows
already carried, as the reference does; pass ``keep_properties=True`` to add to
them:

.. doctest::

   >>> measured.select_props("ar").props
   {'ar': [2.1, 3.0, 10.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}
   >>> measured.map_props({"ar": "area_um2"}).props
   {'area_um2': [2.1, 3.0, 10.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}
   >>> measured.remove_props().props
   {}
   >>> sorted(measured.props)
   ['ar', 'w']
   >>> measured is metal1, sorted(metal1.props)
   (True, ['ar', 'w'])

``metal1`` is a **deep** layer: five stored rows, one of them ``CHILD``'s
square, which is placed six times. The reshaped layers answer on its
flattened rows -- ten, one per placement, each carrying its stored row's
value, and in another order than the stored rows -- while ``evaluate`` and
``selected_if`` above keep the five stored rows. On a flat layer the reshaped
layer keeps the input's rows and order.

In 1.3.1 (not re-checked for 1.4.0) these property commands (``select_props``, ``map_props``,
``remove_props``, ``merged_props`` and a ``join`` of property-carrying rows) on a
deep layer flatten it **without writing a** ``[FLAT]`` **line** to the log, and
``davinci.cpproute.log_summary()`` does not count that flattening; the size of
the answer (``.size``) is the place to see it. The placed geometry is the same as
the flattened layer's.

:meth:`~davinci.Layer.merged_props` merges the geometry and joins the values
of what merged, taking the maximum per name; it is the reference's
``merged`` with the join spelled out (``merge_props`` is the same command).
On a deep layer it merges the flattened rows, as the reshaping commands above
do (see the note under :ref:`usage-properties`). The merge and the join of
the values run in C++.

.. note::

   **Aggregates need no command.** KLayout needs ``area_sum``,
   ``perimeter_sum`` and ``length_sum`` because its expressions are
   declarative. A Davinci deck is Python, so ``if layer.area() >= x:`` is
   ordinary control flow over a scalar that already exists
   (:doc:`whole_layer_answers`).

.. seealso::

   :ref:`usage-properties`
      The full treatment: the language, ``skip``, absent values, joining
      across a merge, per-net expressions.
   :doc:`../commands/properties`
      The command table.
   :mod:`davinci.expressions`
      What the language supports, and why a missing property compares false.
   KLayout
      The ``Region#select``, ``Region#with_values`` and ``Region#merged``
      family with ``join_properties``; Davinci keeps the notation and adds
      ``select_props`` / ``map_props`` / ``remove_props`` for reshaping the
      table.
