.. _syntax-10-labels:

Labels
======

A label layer holds text at a point, and :meth:`~davinci.Layer.texts` is the
one command that reads it: by literal, by glob, and optionally as boxes so a
rule can relate the labels to geometry. This page is the reference for that
call; :doc:`/guide/labels` explains what a label layer is and why it is a
different layer from the geometry on the same number.

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   labels = layout.read_labels(63, 0)

.. list-table::
   :header-rows: 1

   * - command
     - answers
   * - :meth:`Layout.read_labels(layer, texttype) <davinci.Layout.read_labels>`
     - The labels on one layer/texttype pair, as a layer of kind ``"text"``.
   * - :meth:`~davinci.Layer.texts` ``(*args)``
     - The labels matching a pattern -- a bare string is a **glob**, as the
       reference reads it; :func:`~davinci.text` makes it a literal and
       :func:`~davinci.pattern` says glob out loud. Positional only: at most
       one pattern, then at most one output mode. With no pattern, every label
       matches. The glob alphabet is ``*``, ``?`` and ``[...]``; ``{a,b}``
       alternation is refused by name.
   * - :meth:`~davinci.Layer.texts_not` ``(*args)``
     - The complement -- the labels that do **not** match -- with the same
       arguments.
   * - :data:`~davinci.as_boxes`
     - Output mode: a polygon layer of 2 dbu boxes at the label points,
       which is what a rule relating labels to metal wants.

The demo layout carries ``VDD``, ``VSS`` and ``net1`` on layer 63/0:

.. doctest::

   >>> labels.lay_type, labels.size
   ('text', 3)
   >>> list(labels.text_array.text)
   ['VDD', 'VSS', 'net1']
   >>> labels.texts("VDD").size                      # a bare string is a glob
   1
   >>> labels.texts("V*").size
   2
   >>> labels.texts(davinci.pattern("V*")).size       # glob, said out loud
   2
   >>> labels.texts(davinci.text("VDD")).size         # a literal
   1
   >>> labels.texts_not("V*").size                    # the complement
   1
   >>> labels.texts().size                            # no pattern: every label
   3
   >>> labels.texts("V*").lay_type                    # a reference into the label layer
   'text_ref'

As boxes, the answer is an ordinary polygon layer, 2 database units on a side
and centred on the label point, so the relational selectors take it like any
other polygon layer:

.. doctest::

   >>> boxes = labels.texts("VDD", davinci.as_boxes)
   >>> boxes.lay_type, boxes.size
   ('polygon', 1)
   >>> str(boxes.bbox)
   '(4.999,-2.501;5.001,-2.499)'

.. note::

   :data:`~davinci.as_dots` is not implemented for ``texts``: a generated edge
   layer carries the polygon owner of its source, and a label layer has none.
   The call refuses by name rather than inventing an owner.

.. warning::

   :meth:`~davinci.Layout.read_labels` refuses under a
   :meth:`~davinci.Layout.global_transform`, and a label layer cannot be written
   into a report -- the ``.lyrdb`` format has no text item, and a label is not a
   shape. Turn the labels into boxes first if a rule must report them.

.. seealso::

   KLayout DRC: ``Layer#texts`` and ``Layer#texts_not`` on a text layer, with
   the same bare-string-is-a-glob reading and the same ``text(...)`` /
   ``pattern(...)`` wrappers; ``as_boxes`` is the reference's ``as_boxes``
   too. Difference: ``as_dots`` is refused here.

   :doc:`/guide/labels` -- label layers versus geometry on the same number;
   :doc:`relational_selectors` -- what to do with the boxes;
   :doc:`/api/options` -- ``text``, ``pattern`` and the output modes.
