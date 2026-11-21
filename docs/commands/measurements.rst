.. _syntax-14-scalars-and-measurement:

Scalars and measurement
=======================

Seven commands answer a number about a layer rather than another layer, and
every one of those numbers is exact: an integer count, or a
:class:`~davinci.ScaledInteger` that carries its value in database units
beside its scale and divides only when asked. This page is the reference for
them; :doc:`/guide/whole_layer_answers` explains why nothing here is a float.

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)

.. list-table::
   :header-rows: 1

   * - command
     - answers
   * - :meth:`~davinci.Layer.area` ``()``
     - Total area. With bounds, the polygons whose area fits.
   * - :meth:`~davinci.Layer.perimeter` ``()``
     - Total perimeter. With bounds, the polygons whose perimeter fits.
   * - :meth:`~davinci.Layer.count` ``()``
     - How many raw objects the **flat projection** holds.
   * - :meth:`~davinci.Layer.hier_count` ``()``
     - How many raw objects there are with each cell counted **once**.
   * - :attr:`~davinci.Layer.size` · ``len(layer)``
     - How many rows this layer holds. **A property**, no parentheses.
   * - :attr:`~davinci.Layer.bbox`
     - The :class:`~davinci.Box` bounding every row. **A property**, no parentheses.
   * - :meth:`~davinci.Layer.is_empty` ``()``
     - Whether the layer holds no rows.

.. note::

   **Properties versus calls.** :attr:`~davinci.Layer.size`,
   :attr:`~davinci.Layer.bbox` and :attr:`~davinci.Layer.props` are read as
   attributes, without parentheses, because that is how the PDK decks spell
   them; everything else here is called -- :meth:`~davinci.Layer.is_empty`
   **is** a call although it reads like the others.

The demo's metal layer stores five polygons, one of them in a cell placed six
times:

.. doctest::

   >>> metal1.size, len(metal1)              # stored rows
   (5, 5)
   >>> metal1.hier_count()                   # raw objects, each cell once
   5
   >>> metal1.count()                        # raw objects in the flat projection
   10
   >>> metal1.is_empty()
   False
   >>> metal1.area()                         # exact, in square microns
   <davinci.ScaledInteger 29.1 um2 value=29100000 dbu=1000>
   >>> metal1.area().value                   # the integer, in square dbu
   29100000
   >>> metal1.area().microns                 # the exact rational
   Fraction(291, 10)
   >>> metal1.perimeter()
   <davinci.ScaledInteger 89.4 um value=89400 dbu=1000>
   >>> str(metal1.bbox)
   '(0,-3;18,6)'
   >>> metal1.bbox.width, metal1.bbox.coords_dbu
   (<davinci.ScaledInteger 18 um value=18000 dbu=1000>, (0, -3000, 18000, 6000))

**``area`` and ``perimeter`` are overloaded on purpose**: bare, they are the
scalar; with bounds, they are the row filter of :doc:`row_filters` and return
a layer -- which is what ``contbar.area(0.0, cntb_a1_area)`` in a deck means:

.. doctest::

   >>> small = metal1.area(0.0, 2.0)          # a FILTER: the rows under 2 um2
   >>> small.size, small.lay_type
   (6, 'polygon_ref')

**``count()`` does not flatten.** The number comes from the placement
multiplicities (a native count over the placements), without
copying any polygon -- so the flattener never runs for it. Both counts are **raw
objects, not merged regions**, so overlapping rows count separately. The
area, by contrast, is the area of the flat projection with every placement
counted: the child square's 1 µm² appears six times in the 29.1 above.

.. warning::

   **Nothing here is a float.** An area in square microns is rarely a
   representable double, and every deck use of it is a ratio in which the
   scale cancels, so the value carries an integer beside its scale and
   ``part.area() / whole.area()`` is a :class:`fractions.Fraction`, unrounded.
   Compare fractions, or take ``.value`` and compare integers; do not round
   to a float and then compare.

.. note::

   On a :term:`reference layer` of a :term:`deep` layer -- a selection of a
   layer whose rows sit in placed cells -- ``area()`` and ``perimeter()``
   count every placed copy of the selected rows. Stored row 0 is the child square, row 1 the 2.1 µm² bar:

   .. doctest::

      >>> picked = metal1.select([0, 1])
      >>> picked.lay_type, str(picked.area())     # the square six times, plus 2.1
      ('polygon_ref', '8.1')

   See :doc:`deep_and_flat`.

.. seealso::

   KLayout DRC: ``Region#area``, ``Region#perimeter``, ``Region#count``,
   ``Region#hier_count``, ``Region#bbox``, ``Region#is_empty``, with the same
   two meanings of ``area`` and ``perimeter``. Difference: the totals are exact
   :class:`~davinci.ScaledInteger` values rather than floats.

   :doc:`/guide/whole_layer_answers` -- the model and the empty-box rule;
   :doc:`/api/results` -- :class:`~davinci.Box` and
   :class:`~davinci.ScaledInteger`; :doc:`row_filters` -- the bounded forms.
