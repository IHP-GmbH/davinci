.. _syntax-13-density:

Density commands
================

A density rule asks how much of a window a layer covers, window by window over
a grid. :meth:`~davinci.Layer.with_density` answers the windows whose ratio
falls inside a band and :meth:`~davinci.Layer.without_density` the ones
outside it; both return the windows as a polygon layer whose rows carry their
measurements, ready for :meth:`~davinci.Layer.output` to write with the
reference deck's text block. This page is the reference for the calls and
their options.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   nwell = layout.read_layer(31, 0)

The calls and options
---------------------

.. code-block:: python

   m1.with_density(0.2, 0.7, davinci.tile_size(100.0), davinci.padding_zero)
   m1.without_density(0.0, 0.2, davinci.tile_size(100.0))

.. list-table::
   :header-rows: 1

   * - command
     - answers
   * - :meth:`~davinci.Layer.with_density` ``(lo, hi, *options, **keywords)``
     - The tiles whose density falls inside a range.
   * - :meth:`~davinci.Layer.without_density` ``(lo, hi, *options, **keywords)``
     - The tiles whose density falls outside it.

Options, as positional markers or as keywords (:doc:`/api/density`):
:func:`~davinci.tile_size`, :func:`~davinci.tile_step`,
:func:`~davinci.tile_origin`, :func:`~davinci.tile_count`,
:func:`~davinci.tile_boundary`, and the padding policy
:data:`~davinci.padding_zero` or :data:`~davinci.padding_ignore`.

The demo layout's metal spans about 18 by 9 µm; on 5 µm windows six of them
hold less than 20 % metal:

.. doctest::

   >>> thin = metal1.with_density(0.0, 0.2, davinci.tile_size(5.0))
   >>> thin.size, thin.lay_type
   (6, 'polygon')
   >>> metal1.without_density(0.0, 0.2, davinci.tile_size(5.0)).size
   2
   >>> metal1.with_density(0.0, 0.2, tile_size=5.0).size                 # the keyword form
   6
   >>> metal1.with_density(0.0, 0.2, tile_size=(5.0, 5.0), tile_step=(5.0, 5.0)).size
   6
   >>> metal1.with_density(0.0, 0.2, tile_size=5.0, tile_count=(2, 2)).size
   3

What a density marker carries
-----------------------------

Every window a scan answers carries its measurements as row properties --
``density_num2`` and ``density_den2`` (twice
the material area inside the window and twice the window's denominator, in
square database units, exact), ``density_lo_ppm`` / ``density_hi_ppm`` (the
band, in parts per million) and ``density_mode`` (0 for ``with_density``, 1
for ``without_density``):

.. doctest::

   >>> sorted(thin.props)
   ['density_den2', 'density_hi_ppm', 'density_lo_ppm', 'density_mode', 'density_num2']
   >>> thin.props["density_num2"]           # twice the metal area in each window, in dbu^2
   [8000000.0, 0.0, 5800000.0, 0.0, 8000000.0, 0.0]
   >>> thin.props["density_den2"][0]        # twice a 5 x 5 um window
   50000000.0

They survive :meth:`~davinci.Layer.select`, :meth:`~davinci.Layer.join` and the
property commands, and :meth:`~davinci.Layer.output` writes them beside the
window as the eight text lines the upstream IHP deck writes:

.. code-block:: text

   Local Density Window Violation
   window_bbox_um    : (x1,y1) - (x2,y2)
   window_area_um2   : W
   layer_area_um2    : A
   ratio_percent     : R
   limit_percent     : L (min|max)
   gap_percent       : G (below|above limit)
   area_gap_um2      : G * W

Which bound is the limit is read off the band, the way the decks spell their
rules: ``with_density(0, L)`` is a **min** rule at ``L`` (the window is below
it), ``with_density(L, 1)`` a **max** rule at ``L``, ``without_density(lo, hi)``
names the bound the window fell outside, and a band open on neither side
reports the nearer bound with a gap of zero. Every percent is the exact
rational of the integers, rounded once to three decimals (half to even) -- the
reference formats a double, so the last digit can differ where the double was
not exact; the integers are the contract. :meth:`~davinci.Layer.output` with
``notes`` left at its default writes this block; passing ``notes=None``
writes the bare window and ``notes=[...]`` replaces the block (see
:doc:`output`, which shows the written lines).

.. note::

   :data:`~davinci.padding_ignore` divides by the boundary area inside each
   window, so it needs a :func:`~davinci.tile_boundary`; without one the call
   refuses rather than guessing a boundary:

   .. doctest::

      >>> metal1.with_density(0.0, 0.2, davinci.tile_size(5.0), davinci.padding_ignore)
      Traceback (most recent call last):
      TypeError: with_density(padding_ignore) needs tile_boundary: ...
      >>> metal1.with_density(0.0, 0.2, davinci.tile_size(5.0),
      ...                     davinci.tile_boundary(nwell), davinci.padding_zero).size
      6
      >>> metal1.with_density(0.0, 0.2, davinci.tile_size(5.0),
      ...                     davinci.tile_boundary(nwell), davinci.padding_ignore).size
      0

.. seealso::

   KLayout DRC: ``Region#with_density`` and ``Region#without_density`` with
   the same ``tile_size`` / ``tile_step`` / ``tile_origin`` / ``tile_count`` /
   ``tile_boundary`` / ``padding_zero`` / ``padding_ignore`` options. The
   measurements ride along as row properties here, which the reference does
   not keep.

   :doc:`/guide/density` -- the model; :doc:`output` -- the text block a
   density marker writes; :doc:`/api/density` -- the option objects.
