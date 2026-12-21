.. _usage-14-labels:

Labels
======

A label is text at a point, and a design carries thousands of them -- pin
names, net names, markers a deck reads to find the pads. This page covers
reading a label layer, selecting labels by their text, turning them into
markers a geometric command can use, and -- because the reference groups them
together -- the **user properties** a row can carry and the expression
language that writes and reads them.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   labels = layout.read_labels(63, 0)
   flat = davinci.Layout("flat.gds")
   fmetal1 = flat.read_layer(8, 0)
   fpoly = flat.read_layer(30, 0)

Reading a label layer
---------------------

:attr:`~davinci._core.Layout.label_layers` lists the ``(layer, texttype)`` pairs
the file holds, and :meth:`~davinci.Layout.read_labels` reads one of them:

.. doctest::

   >>> layout.label_layers
   [(63, 0)]
   >>> labels = layout.read_labels(63, 0)
   >>> labels.lay_type, labels.size
   ('text', 3)
   >>> list(labels.text_array.text)
   ['VDD', 'VSS', 'net1']
   >>> labels.text_array.x.tolist(), labels.text_array.y.tolist()
   ([5000, 5000, 20500], [-2500, -1400, 500])

The columns are a :class:`davinci.TextArray`: the string, the anchor point in
database units, and the cell-transform variant each label sits in.

.. note::

   **63/0 as geometry and 63/0 as labels are two different layers**, with two
   sets of tables and two handles. Forgetting one leaves the other alone, and
   ``read_labels`` raises ``NotImplementedError`` under a global transform:
   the transform has no text receiver yet, and labels that ignored it beside
   polygons that honoured it would misregister every text.

Selecting by text
-----------------

:meth:`~davinci.Layer.texts` keeps the labels whose text matches. A bare string
is a **glob**, as the reference reads it; :func:`davinci.text` says "this
exact string" and :func:`davinci.pattern` says "this glob" out loud:

.. doctest::

   >>> labels.texts("VDD").size
   1
   >>> labels.texts("V*").size
   2
   >>> labels.texts(davinci.pattern("V*")).size
   2
   >>> labels.texts(davinci.text("VDD")).size
   1
   >>> labels.texts_not("V*").size
   1
   >>> labels.texts().size
   3

With no pattern every label matches. The answer is a reference into the label
layer -- ``lay_type`` ``'text_ref'`` -- so ``texts`` costs one index array and
copies nothing.

From a label to a marker
------------------------

A text layer is not geometry: it has no ``x``/``y`` columns, no ``bbox``, and
the relational selectors refuse it. To use labels in a geometric question,
ask for them **as boxes** -- a 2 x 2 dbu box on every anchor point, as a
polygon layer:

.. doctest::

   >>> vdd = labels.texts("VDD", davinci.as_boxes)
   >>> vdd.lay_type, vdd.size
   ('polygon', 1)
   >>> str(vdd.bbox)
   '(4.999,-2.501;5.001,-2.499)'
   >>> metal1.interacting(vdd).size
   1

That is how a deck finds *the metal the VDD label sits on*.
:data:`davinci.as_dots` -- the same anchors as degenerate edges -- raises
``NotImplementedError`` on a label layer: a generated edge layer carries the
polygon owner of its source, which a label has not got.

.. warning::

   A text layer cannot be written to a ``.lyrdb``: the format has no text item
   and a label is not a shape, so :meth:`~davinci.Layer.output` raises a
   ``TypeError`` rather than inventing a box. Write the ``as_boxes`` form
   when a label itself is the finding.

.. _usage-properties:
.. _usage-properties-evaluate-selected-if-merged-props-evaluate-nets:

Properties: ``evaluate``, ``selected_if``, ``merged_props``, ``evaluate_nets``
------------------------------------------------------------------------------

A row can carry named **user properties** -- one value per row, a number or a
string -- and three commands write, read and join them. Nothing read from a
file carries any; only :meth:`~davinci.Layer.evaluate`,
:func:`davinci.evaluate_nets`, :meth:`~davinci.Connectivity.antenna_check`
(each marker's ratio and areas, :doc:`connectivity_and_antenna`) and the
density scan (:doc:`density`) put them there. These are computed annotations, not the GDS ``PROPATTR`` records.

The work is written as a **program**, in KLayout's expression notation,
because that is how the reference takes it:

.. doctest::

   >>> annotated = metal1.evaluate("put('ar', shape.area)")   # writes IN PLACE
   >>> annotated is metal1
   True
   >>> metal1.props
   {'ar': [1.0, 2.1, 3.0, 10.0, 8.0]}
   >>> big = metal1.selected_if("value('ar') > 5.0")           # reads: the rows it holds for
   >>> big.size, big.props
   (2, {'ar': [10.0, 8.0]})

``evaluate`` returns its receiver with the columns written -- a deck's
``layer.evaluate(...)`` relies on that -- and ``selected_if`` returns a
reference over the rows the program's **last** statement was true of, carrying
their values. ``split_if`` returns both halves as a tuple.

.. note::

   **A second ``evaluate`` replaces the property table** unless you pass
   ``keep_properties=True``, which is the reference's default too:

   .. doctest::

      >>> metal1.evaluate("put('w', shape.bbox.width)").props
      {'w': [1.0, 3.0, 2.0, 10.0, 10.0]}
      >>> sorted(metal1.evaluate("put('ar', shape.area)", keep_properties=True).props)
      ['ar', 'w']

The language is a **closed list** and everything outside it raises rather than
being approximated: ``var`` and ``;``, numbers and single- or double-quoted
strings, arithmetic (``+ - * / %`` and unary ``-`` / ``+``), the six
comparisons, ``&& || !``, the ternary, ``put``, ``skip``, ``value`` and the
bare-name shortcut, the measurements ``shape.area``, ``shape.perimeter``,
``shape.holes``, ``shape.bbox.width``, ``shape.bbox.height``, and -- in
``evaluate_nets`` only -- ``area``, ``area(sym)``, ``perimeter`` and
``perimeter(sym)``. Values are in
**microns**, computed from an exact integer and divided once. A
``scales(...)``, ``aniso(...)`` or ``aniso_and_scales(...)`` wrapper around
the whole program as one quoted string -- ``scales("put('a', shape.area)")``,
the form a deck writes -- is accepted and ignored: this surface is flat, so
there are no cell variants for the hint to form. Used inside a program, the
same names are refused like any other unknown function.

.. doctest::

   >>> metal1.evaluate("put('big', shape.area > 5.0 ? 1 : 0)").props
   {'big': [0.0, 0.0, 0.0, 1.0, 1.0]}
   >>> metal1.evaluate("skip(shape.area < 5.0); put('kept', 1)").size
   2
   >>> metal1.evaluate("frobnicate(1)")
   Traceback (most recent call last):
   davinci.expressions.ExpressionError: frobnicate() is not part of the expression language this engine implements

``skip`` is the one thing that does not happen in place: a layer's vertices
are shared with every reference into it, so the kept rows come back as a new
reference rather than re-indexing the receiver.

**A property no row carries compares false**, for equality and for ordering
alike -- absent is NaN, and that is the reference's answer too:

.. doctest::

   >>> metal1.selected_if("value('missing') == 0").size
   0
   >>> metal1.selected_if("value('missing') >= 1.0").size
   0

Joining properties across a merge
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:meth:`~davinci.Layer.merged_props` merges and joins the properties of what
merged, taking the **maximum** per name. A ``join`` of property-carrying rows
keeps every column, with ``None`` where a row has no value:

.. doctest::

   >>> left = fmetal1.select([0, 1]).evaluate("put('A', 17); put('C', 2.5)")
   >>> right = fmetal1.select([0, 1]).evaluate("put('A', 1); put('B', 5)")
   >>> left.join(right).props
   {'A': [17.0, 17.0, 1.0, 1.0], 'B': [None, None, 5.0, 5.0], 'C': [2.5, 2.5, None, None]}
   >>> left.join(right).merged_props().props
   {'A': [17.0, 17.0], 'B': [5.0, 5.0], 'C': [2.5, 2.5]}

``merged(N)`` takes an **overlap count**: the ground at least ``N`` input
polygons share, so ``merged()`` is the union and ``merged(2)`` is what two
overlapping shapes have in common. Every count is answered in C++, and so is a layer carrying a net or property column --
``merged_props`` here -- whose merged rows take their joined values from the
merge's own groups (see :doc:`../internals/cpp_route`).

.. note::

   The join above runs on a **flat** design (``flat.gds`` is the demo layout
   with its hierarchy expanded), so its rows and values line up with the
   rows read. For a deep property-carrying layer, projection first expands
   placed rows with their source properties aligned. A ``join`` concatenates
   those rows; a property merge can combine several projected rows into one
   merged polygon and takes the maximum of each contributing property.
   The resulting geometry and property columns follow the merged rows, not
   one unchanged row per source placement. Row count and order can therefore
   change. In 1.3.1 that direct property projection wrote no ``[FLAT]`` log
   line (:doc:`properties`; not re-checked for 1.4.0). See
   :ref:`syntax-deep-and-flat-where-a-command-runs`.

Per-net expressions
^^^^^^^^^^^^^^^^^^^

:func:`davinci.evaluate_nets` runs one program **per net** and annotates the
primary layer's shapes with what it put -- the antenna pattern, and the only
producer of properties a deck actually spells. Inside it, ``area`` and
``perimeter`` are the primary's per-net totals and ``area(sym)`` /
``perimeter(sym)`` are a named secondary's; ``skip(flag)`` drops a net's rows:

.. doctest::

   >>> netter = flat.connectivity()
   >>> netter.connect(fpoly, fmetal1)
   >>> ratio = davinci.evaluate_nets(fpoly, {"m": fmetal1}, "put('ar', area(m) / area)")
   >>> ratio.props
   {'ar': [20.0..., 0.0, 0.0]}
   >>> netter.evaluate_nets(fpoly, {"m": fmetal1},
   ...                      "skip(area(m) == 0); put('ar', area(m) / area)").props
   {'ar': [20.0...]}

The poly strip that crosses the two metal bars is on a net with 18 um\ :sup:`2`
of metal against 0.9 um\ :sup:`2` of poly; the other two poly shapes touch no
metal. The answer is a new layer whose rows need not follow the primary
layer's row order (here the strip comes first), so read a value together with
its row's geometry, never by the primary's index. The ``copy(...)`` output
spellings are **not** implemented.

The full signature is ``evaluate_nets(primary_layer, secondary_layers,
expression, variables=None, into=None)``. ``secondary_layers`` is a dict of
name to layer; ``variables`` is a dict of values the program may name; and
``into`` is an earlier answer whose columns the new one carries -- it is read,
never modified, so re-bind the result: ``acc = davinci.evaluate_nets(...,
into=acc)``, the accumulation the IHP antenna rules write. A program that
``skip``\ s cannot be given an ``into`` (``NotImplementedError``).

``evaluate_nets`` follows the connectivity's flat or deep route. The two paths
produce the same projected geometry and per-net values; see
:doc:`connectivity_and_antenna`.

.. seealso::

   :doc:`../commands/labels`
      The ``texts`` command table.
   :doc:`../commands/properties`
      The property command table: ``select_props``, ``map_props``,
      ``remove_props`` and the rest.
   :doc:`properties`
      The short tour of the property commands.
   :mod:`davinci.expressions`
      The expression language, statement by statement.
   KLayout
      ``Texts#with_text`` / ``Texts#with_match`` and ``Region#texts`` are the
      counterparts of :meth:`~davinci.Layer.texts`; a bare string is a glob
      in both. KLayout's ``Region#with_values`` / ``Region#select`` family
      reads the same expression language; Davinci evaluates it over whole
      columns and refuses anything outside the closed list instead of
      approximating it.
