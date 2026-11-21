.. _syntax-11-connectivity-and-antenna:

Connectivity and antenna
========================

A :class:`~davinci.Connectivity` -- the reference's *netter* -- turns declared
layer connections into nets, hands every row of a layer its net id, and runs
the antenna rule net by net. The net ids are what the property constraints of
the checks (:data:`~davinci.props_eq`, :data:`~davinci.props_ne`) compare.
This page is the reference for the calls; :ref:`usage-connectivity` in the
guide is the worked explanation of what connects, what carries the net and
how the antenna rule is computed.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   via = layout.read_layer(19, 0)
   poly = layout.read_layer(30, 0)
   nwell = layout.read_layer(31, 0)

Declaring and extracting
------------------------

.. code-block:: python

   conn = layout.connectivity()             # or layout.netter()
   conn.connect(m1, via1)
   conn.connect_global(substrate, "SUBSTRATE")
   conn.extract()
   m1_nets = conn.nets(m1)                  # every row carries its net id

.. list-table::
   :header-rows: 1

   * - command
     - does
   * - :meth:`Layout.connectivity() <davinci.Layout.connectivity>` · :meth:`~davinci.Layout.netter`
     - A **new** netter each call; a bare :meth:`Layer.nets() <davinci.Layer.nets>`
       resolves the newest one.
   * - :meth:`~davinci.Connectivity.connect` ``(a, b)``
     - Declare two layers electrically joined where their shapes touch.
   * - :meth:`~davinci.Connectivity.connect_global` ``(layer, name)``
     - Join every shape of a layer into one named global net.
   * - :meth:`~davinci.Connectivity.soft_connect` ``(a, b)``
     - Declare a soft connection -- **joined like a hard one here**.
   * - :meth:`~davinci.Connectivity.soft_connect_global` ``(layer, name)``
     - Soft-connect a layer to a named global net.
   * - :meth:`~davinci.Connectivity.connect_implicit` ``(*patterns)``
     - Join same-named subnets whose label matches a glob.
   * - :meth:`~davinci.Connectivity.connect_explicit` ``(*args)``
     - Join the listed net names, connected or not.
   * - :meth:`~davinci.Connectivity.clear_connections` ``()``
     - Forget every layer, pair and declaration.
   * - :meth:`~davinci.Connectivity.extract` ``()``
     - Run the net extraction now (it runs by itself on the first ``nets``).
   * - :meth:`~davinci.Connectivity.nets` ``(layer)``
     - The layer's rows, each carrying its net id.
   * - :meth:`~davinci.Connectivity.antenna_check` ``(gate, metal, ratio, *diodes)``
     - The antenna rule: metal area against connected gate area, per net -- below.
   * - :func:`~davinci.evaluate_nets` ``(primary_layer, secondary_layers, expression, variables=None, into=None)``
     - Run one expression per net and annotate the primary's shapes. The module
       function uses the layout's newest netter;
       :meth:`~davinci.Connectivity.evaluate_nets` is the same call on a netter
       you name.

:meth:`~davinci.Connectivity.top_level`, :meth:`~davinci.Connectivity.name_prefix`
and :meth:`~davinci.Connectivity.cache_rule_pairs` are accepted for deck
compatibility and consume nothing.

On the demo layout the poly strip crosses both metal bars, so the two bars
and the strip are one net, while each placement of the child cell's square is
a net of its own with its two vias. This demo's C++ extraction on a CPU run
answers flat, with one row per placed copy: ten metal rows here. Other native
extractions can retain untorn stored rows, as explained below:

.. doctest::

   >>> conn = layout.connectivity()
   >>> conn.connect(metal1, poly)
   >>> conn.connect(metal1, via)
   >>> conn.nets(metal1).net_ids.tolist()      # bar A and bar B share net 2 with the strip
   [0, 1, 2, 2, 3, 4, 5, 6, 7, 8]
   >>> conn.nets(via).net_ids.tolist()         # two vias in each placed square
   [3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8]
   >>> conn.nets(poly).net_ids.tolist()
   [9, 2, 10]
   >>> metal1.nets().net_ids.tolist()          # the reference's spelling: the newest netter
   [0, 1, 2, 2, 3, 4, 5, 6, 7, 8]

.. note::

   **``nets(layer)`` attaches net ids without merging the geometry.** Untorn
   deep layers retain their stored rows. If a layer has rows
   whose placements belong to different nets, its answer forks copies into
   their resolution frames so that each can carry its net id. The demo above
   answers with placed copies; this is not a representation rule for the route.
   The id column follows a selection
   (:meth:`~davinci.Layer.select`, a row filter) and survives
   :meth:`~davinci.Layer.merged`, and a builder drops it (checked on the demo
   for :meth:`~davinci.Layer.sized`, :meth:`~davinci.Layer.extents`,
   :meth:`~davinci.Layer.hulls` and ``&``). A layer that was never named in a ``connect`` is refused by name,
   as is ``nets`` after :meth:`~davinci.Connectivity.clear_connections`.

The property constraints
------------------------

A net-carrying receiver is what :data:`~davinci.props_eq` and
:data:`~davinci.props_ne` need; the caller merges it, and the ids survive the
merge:

.. doctest::

   >>> nets = conn.nets(metal1).merged()
   >>> nets.space(0.23, davinci.props_eq).size     # bar A and bar B: the SAME net
   1
   >>> nets.space(0.23, davinci.props_ne).size     # ... so no different-net pair
   0

:data:`~davinci.props_copy` -- stamping every marker with its subject's net --
runs on the C++ route when the receiver supplies the per-marker net labels.
On the demo, ``nets`` above is flat and
``nets.width(0.23, davinci.props_copy)`` answers the neck's marker. A native
netted layer can also retain untorn stored rows; flatness is not a route invariant.

The antenna rule
----------------

Per net, the effective metal area against the effective gate area, where a
layer's effective area is ``A * area_factor + P * perimeter_factor``:
:func:`~davinci.perimeter_only` ``(L, t)`` is ``(0, t)``,
:func:`~davinci.area_and_perimeter` ``(L, t)`` is ``(1, t)``, and a bare layer
or :func:`~davinci.area_only` ``(L)`` is ``(1, 0)``. The answer is the merged
metal of every violating net, a polygon layer carrying its net ids -- empty when
nothing violates. On the demo, the strip's net has 0.9 µm² of gate against 18
µm² of metal:

.. doctest::

   >>> bad = conn.antenna_check(poly, metal1, 2.0)      # metal area / gate area > 2
   >>> bad.size, bad.lay_type
   (2, 'polygon')
   >>> sorted(bad.props)
   ['agate', 'ametal', 'max_ratio', 'max_ratio_eff', 'ratio']
   >>> bad.props["ratio"], bad.props["agate"], bad.props["ametal"]
   ([20.0, 20.0], [0.9, 0.9], [18.0, 18.0])
   >>> conn.antenna_check(poly, metal1, 200.0).size      # a ratio nothing reaches
   0
   >>> conn.antenna_check(poly, davinci.perimeter_only(metal1, 0.54), 2.0).size
   2

Tagged antenna values
^^^^^^^^^^^^^^^^^^^^^

Every marker carries the reference's values as properties, and
:meth:`~davinci.Layer.output` writes them as tagged report values such as
``[#ratio] float: 34``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - value
     - when and what it reports
   * - ``ratio``
     - Always: effective metal area divided by effective gate area.
   * - ``max_ratio``
     - The rule limit, when it is above the reference's ``db::epsilon``.
   * - ``max_ratio_eff``
     - The diode-adjusted limit, only when its relative change reaches
       ``db::epsilon``.
   * - ``agate`` / ``ametal``
     - The effective area for a default ``(1, 0)`` operand; for a non-default
       operand, the applicable raw area.
   * - ``pgate`` / ``pmetal`` and the ``*_factor`` values
     - The applicable raw perimeter and the factors of a non-default operand.
   * - ``agate_eff`` / ``ametal_eff``
     - The effective area of a non-default operand.
   * - ``adiodes`` / ``diode_factors``
     - Parenthesised lists in operand order whenever diode operands were
       supplied.

A ``[diode, f]`` argument raises the allowed ratio by ``f`` per square micron
of diode on the net; a bare diode layer skips any net it touches. A diode layer
must itself have been named in a ``connect``. Integer areas are converted in
the reference's left-to-right double operation order. Float values use
``%.12g`` and tags are emitted in deterministic name-sorted order, so consumers
compare values by name rather than report-item position. The violation
predicate remains an exact strict ``>`` comparison.

:func:`~davinci.evaluate_nets` evaluates ``area``, ``perimeter`` and named
secondary measurements per net, on flat and on deep layers. Its ``into``
argument accumulates named columns on an earlier result over the same primary
layer. See :ref:`the expression guide
<usage-properties-evaluate-selected-if-merged-props-evaluate-nets>`.

.. seealso::

   KLayout DRC: ``DRC#connect``, ``DRC#connect_global``, ``DRC#soft_connect``,
   ``DRC#connect_implicit``, ``DRC#connect_explicit``, ``DRC#clear_connections``,
   ``Layer#nets`` and ``Netter#antenna_check``. Differences: ``nets`` answers
   the registered rows rather than merged net shapes, and a soft connection is
   joined exactly like a hard one (the directional check is not implemented,
   see :doc:`not_implemented`).

   :ref:`usage-connectivity` -- the model in full; :doc:`checks` -- the
   property constraints as check options; :doc:`/api/connectivity` -- every
   method of the netter and the antenna operands.
