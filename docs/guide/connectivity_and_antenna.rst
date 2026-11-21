Connectivity and antenna
========================

A connectivity -- the reference's **netter** -- turns "these layers are joined
where their shapes touch" into nets, hands every row of a layer its net id,
and runs the antenna rule net by net. This page is the tour: declaring
connections, reading net ids, constraining a check to same-net or
different-net pairs, and the antenna check. The complete worked treatment,
with the measured semantics of every piece, is :ref:`usage-connectivity` in
:doc:`checks`.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   via = layout.read_layer(19, 0)
   poly = layout.read_layer(30, 0)
   nwell = layout.read_layer(31, 0)

Declaring connections
---------------------

.. doctest::

   >>> netter = layout.connectivity()        # or layout.netter(), the reference's name
   >>> netter.connect(metal1, poly)
   >>> netter.connect(metal1, via)

Every layer named in a :meth:`~davinci.Connectivity.connect` is registered and
connected to itself; two shapes are one net when they share an edge, a corner
or any area. Nets are the connected components of that relation across the
whole stack, labelled ``0..N-1``, and the same id means the same net on every
layer of one extraction. The extraction runs on the first
:meth:`~davinci.Connectivity.nets` or
:meth:`~davinci.Connectivity.antenna_check` after a ``connect``; a later
``connect`` invalidates it and the next query extracts again (on a deep stack
the C++ extraction may extend the previous one rather than start over), and
:meth:`~davinci.Connectivity.extract` runs it now.

A ``connect`` also takes a **text layer**: each label becomes the 2 x 2 dbu box
``texts`` makes, connected where it touches, and its string names the net it
lands on. Those names are what
:meth:`~davinci.Connectivity.connect_implicit` (join same-named subnets whose
name matches a glob) and :meth:`~davinci.Connectivity.connect_explicit` (join
the listed net names, matched exactly) act on; both apply at the next
extraction and are cleared by ``clear_connections``.

Reading net ids
---------------

.. doctest::

   >>> metal1_nets = netter.nets(metal1)
   >>> metal1_nets.net_ids
   array([0, 1, 2, 2, 3, 4, 5, 6, 7, 8], dtype=int64)
   >>> netter.nets(poly).net_ids
   array([ 9,  2, 10], dtype=int64)
   >>> netter.nets(via).net_ids
   array([3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8], dtype=int64)

On CPU and GPU runs alike the nets are extracted in C++. In this demo, the six
placements of ``CHILD``'s square appear as six metal rows. That count
describes this extraction, not an invariant:
untorn deep layers retain their stored rows; when placement nets differ, the
affected layer forks row copies into their resolution frames, each with its
net id. The poly strip crosses both metal bars, so the two bars and the strip
share net 2; each placed square is a net of its own with its two vias, nets 3
to 8; the lone poly square and the triangle are nets of their own.
``net_ids`` is a NumPy array, and a select or merge of a netted layer hands it
on as one (the examples below). ``nets`` attaches the :attr:`~davinci.Layer.net_ids` column without
merging geometry; its row identity follows the conditional resolution-frame
fork described above. ``layer.nets()`` with no argument resolves the newest netter.

The column follows every select and survives ``merged()``; a builder -- a
boolean, ``sized``, ``extents``, ``join`` -- drops it, exactly as the reference
erases properties under its default:

.. doctest::

   >>> metal1_nets.with_area(5.0, None).net_ids
   array([2, 2], dtype=int64)
   >>> metal1_nets.merged().net_ids
   array([0, 1, 2, 2, 3, 4, 5, 6, 7, 8], dtype=int64)
   >>> print((metal1_nets & poly).net_ids)
   None

Same net, different net
-----------------------

The property constraints turn a distance check into a same-net or a
different-net question. The receiver must carry nets:

.. doctest::

   >>> nets_merged = metal1_nets.merged()
   >>> nets_merged.space(0.23, davinci.props_eq).size
   1
   >>> nets_merged.space(0.23, davinci.props_ne).size
   0
   >>> metal1.merged().space(0.23, davinci.props_eq)
   Traceback (most recent call last):
   TypeError: space: davinci.props_eq needs net-carrying receivers, and layer 8/0 carries no net column ...

The two bars 0.2 um apart are on the **same** net, so the pair is a
``props_eq`` finding and not a ``props_ne`` one. A check with ``props_eq`` or
``props_ne`` on a layer without nets is **refused**: the reference would
silently check everything or nothing there. ``width`` refuses the two
constraints -- a pair inside one polygon is always same-net -- and takes only
:data:`~davinci.props_copy`, which stamps every marker with its subject's net:

.. doctest::

   >>> markers = metal1_nets.merged().space(0.23, davinci.props_copy)
   >>> markers.size, markers.net_ids
   (1, array([2], dtype=int64))

The antenna rule
----------------

:meth:`~davinci.Connectivity.antenna_check` compares, per net, the effective
area of the metal shapes against the effective area of the gate shapes, and
answers the merged metal of every violating net as a polygon layer carrying
its net ids -- empty when nothing violates:

.. doctest::

   >>> bad = netter.antenna_check(poly, metal1, 2.0)
   >>> bad.size, bad.lay_type, bad.net_ids
   (2, 'polygon', array([2, 2], dtype=int64))
   >>> bad.props
   {'agate': [0.9, 0.9], 'ametal': [18.0, 18.0], 'max_ratio': [2.0, 2.0], 'max_ratio_eff': [None, None], 'ratio': [20.0, 20.0]}
   >>> netter.antenna_check(poly, metal1, 200.0).size
   0

Net 2 holds 18 um\ :sup:`2` of metal against 0.9 um\ :sup:`2` of poly, a ratio
of 20: over a limit of 2, under a limit of 200. Every marker carries the
reference's values as properties -- ``ratio``, ``max_ratio``, ``agate``,
``ametal``, ``max_ratio_eff`` (the limit as the diodes raise it, None where
no diode does), and the perimeter and diode forms where the rule used them -- and
``output`` writes them as the reference's tagged values.

The effective area of a layer is ``A * area_factor + P * perimeter_factor``
in square microns: a bare layer or :func:`~davinci.area_only` is ``(1, 0)``,
:func:`~davinci.perimeter_only` is ``(0, t)`` and
:func:`~davinci.area_and_perimeter` is ``(1, t)``:

.. doctest::

   >>> sidewall = netter.antenna_check(poly, davinci.perimeter_only(metal1, 0.5), 2.0)
   >>> sorted(sidewall.props)
   ['agate', 'ametal_eff', 'max_ratio', 'max_ratio_eff', 'pmetal', 'pmetal_factor', 'ratio']
   >>> sidewall.props["pmetal"][0], sidewall.props["ametal_eff"][0]
   (43.6, 21.8)

A ``[diode, f]`` argument raises the allowed ratio by ``f`` per square micron
of diode on the net; a bare diode layer skips any net it touches. The diode
layer must itself be named in a ``connect`` of this connectivity, or the check
refuses it by name. Areas and perimeters are of the net's shapes **merged**, a
net whose gate area does not exceed one dbu\ :sup:`2` is skipped, and every
quantity is an integer sum with one exact comparison of wide integers; the
factors are the exact rationals the deck wrote.

Globals, and forgetting
-----------------------

:meth:`~davinci.Connectivity.connect_global` joins every shape of a layer into
one named global net -- a substrate, a well -- and re-labels the extraction.
:meth:`~davinci.Connectivity.clear_connections` forgets every layer, pair and
declaration, after which ``nets`` on a layer refuses until it is connected
again:

.. doctest::

   >>> netter.connect_global(nwell, "SUBSTRATE")
   >>> netter.clear_connections()
   >>> netter.nets(metal1)
   Traceback (most recent call last):
   ValueError: nets: this layer was not used in a connect statement of this connectivity

``layout.connectivity()`` is a **new** object each call, and the newest is
what a bare ``layer.nets()`` resolves -- so a rule module that makes its own
and clears it does not wipe the entrypoint's. ``soft_connect`` and
``soft_connect_global`` are declared and honoured but joined exactly like
hard connections; ``top_level``, ``name_prefix`` and ``cache_rule_pairs`` are
accepted for deck compatibility and consume nothing.

.. note::

   The net partition, ``props_eq`` / ``props_ne`` / ``props_copy``,
   :meth:`~davinci.Connectivity.antenna_check` and
   :func:`davinci.evaluate_nets` all have flat and deep forms.

**The extraction is in C++.** On CPU and GPU runs alike a flat stack's nets come from a C++ union-find over the
same rows and the same touch predicate (``davinci._kernel``), and a deep
stack's from the C++ deep extraction; the per-component antenna totals and the
net-aware distance checks under ``props_eq``, ``props_ne`` and ``props_copy``
are answered there too. A flat stack whose coordinates overflow the C++ join
raises ``OverflowError``. The :attr:`~davinci.Layer.net_ids` column is a NumPy array, as the geometry
columns are. See :doc:`../internals/cpp_route`.

.. seealso::

   :ref:`usage-connectivity`
      The complete treatment, with what was measured against the reference.
   :doc:`../commands/connectivity_antenna`
      The command table.
   :doc:`../api/connectivity`
      :class:`davinci.Connectivity` with every method.
   :ref:`usage-properties`
      ``evaluate_nets``, the per-net expression form.
   KLayout
      ``connect``, ``connect_global``, ``connect_implicit``, ``nets`` and
      ``antenna_check`` in the DRC engine are the counterparts of the
      :class:`davinci.Connectivity` methods of the same names; KLayout's
      ``soft_connect`` also checks a soft connection's direction, which
      Davinci does not.
