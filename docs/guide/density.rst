Density checks
==============

A density rule asks how much of a window is covered by a layer, window by
window across the design: *no 100 x 100 um square of metal1 below 20 %*.
:meth:`~davinci.Layer.with_density` answers it as a layer of the windows that
violate, each carrying the numbers the verdict rests on, and
:meth:`~davinci.Layer.output` turns those numbers into the text block a
reviewer expects to read under the marker.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   nwell = layout.read_layer(31, 0)

The scan
--------

Two bounds as fractions of one, then the window options. ``tile_size`` is
required; the step defaults to the size, so the windows tile without
overlapping:

.. doctest::

   >>> low = metal1.with_density(0.0, 0.2, davinci.tile_size(5.0))
   >>> low.size, low.lay_type
   (6, 'polygon')
   >>> metal1.with_density(0.0, 1.0, davinci.tile_size(5.0)).size
   8
   >>> metal1.without_density(0.0, 0.2, davinci.tile_size(5.0)).size
   2

The layer's 18 x 9 um extent gets a 4 x 2 grid of 5 um windows, centred on
its bounding box; six of the eight windows are under 20 % covered, the two
holding the wide bars are not, and ``without_density`` returns exactly those
two. Windows are **not merged**: the reference outputs one box per passing
window and a deck counts them.

The receiver is its **merged** polygons, as the reference merges its input
before measuring, so an overlap is counted once and a density never exceeds 1.

On CPU and GPU runs alike (see :doc:`../internals/cpp_route`) the scan runs in
C++: every window's area is
measured from the receiver's merged region (a ``raw()`` receiver's rows as they
are), with the ``tile_boundary`` and ``padding_ignore`` forms included. On
rectilinear shapes the sums are exact integers. A sloped edge crossing a window's
border is cut with the boolean's integer rounding of the crossing point, so that
window's area can differ from the exact one by that rounding.

Options
-------

Every option has a marker form and a keyword form; the PDK decks write the
keywords:

.. doctest::

   >>> metal1.with_density(0.0, 0.2, tile_size=5.0).size
   6
   >>> metal1.with_density(0.0, 0.2, tile_size=(5.0, 5.0), tile_step=(2.5, 2.5)).size
   37

A step smaller than the size gives overlapping windows -- a 2.5 um step over
the same extent is a 9 x 5 grid, 37 of whose 45 windows are under 20 %.
:func:`~davinci.tile_origin` anchors the grid, :func:`~davinci.tile_count`
fixes how many windows it has, :func:`~davinci.tile_boundary` names the
layer whose area the density is measured against, and the padding policy
says what the part of a window outside that boundary counts as:

.. doctest::

   >>> metal1.with_density(0.0, 0.2, davinci.tile_size(5.0),
   ...                     davinci.tile_boundary(nwell), davinci.padding_zero).size
   6
   >>> metal1.with_density(0.0, 0.2, davinci.tile_size(5.0), davinci.padding_ignore)
   Traceback (most recent call last):
   TypeError: with_density(padding_ignore) needs tile_boundary: ...

:data:`~davinci.padding_zero` counts the outside as empty material, so the
window keeps its full denominator; :data:`~davinci.padding_ignore` clips the
window to the boundary and divides by the area inside it -- which is why it
needs a boundary to clip to -- and skips a window with no boundary area inside
it. The keyword spelling is ``padding="zero"`` or ``padding="ignore"``. A scan
whose grid comes out one window wide and one tall emits no window at all, as in
the reference.

What a window carries
---------------------

Every window carries its measurements as row properties: integer values in
square database units and parts per million, held in NUMBER columns (float64,
exact below ``2**53``, far beyond any density window), which is why they read
back as floats:

.. doctest::

   >>> sorted(low.props)
   ['density_den2', 'density_hi_ppm', 'density_lo_ppm', 'density_mode', 'density_num2']
   >>> low.props["density_num2"][0], low.props["density_den2"][0]
   (8000000.0, 50000000.0)
   >>> low.props["density_lo_ppm"][0], low.props["density_hi_ppm"][0], low.props["density_mode"][0]
   (0.0, 200000.0, 0.0)

``density_num2`` and ``density_den2`` are **twice** the material area inside
the window and twice the window's denominator, so the ratio is exact (here
8 / 50 = 16 %); the band is the rule's bounds in ppm, and ``density_mode`` is
0 for ``with_density`` and 1 for ``without_density``. The values survive
``select``, ``join`` and the property commands (:doc:`properties`).

Writing the block
-----------------

``output()`` on a density layer writes, without being asked, the eight text
lines the reference deck writes under every window. It returns the number of
items written:

.. testcode::

   rep = report("density.lyrdb", layout, "metal1 density")
   print(low.output("M1.j", "min. metal1 density 20 %"))
   rep.save()

   with open("density.lyrdb", encoding="utf-8") as fh:
       text = fh.read()
   print(text.count("Local Density Window Violation"))
   start = text.index("window_bbox_um")
   print(text[start:text.index("</values>", start)])

.. testoutput::

   6
   6
   window_bbox_um    : (-1.000,1.500) - (4.000,6.500)'</value>
       <value>text: 'window_area_um2   : 25.000'</value>
       <value>text: 'layer_area_um2    : 4.000'</value>
       <value>text: 'ratio_percent     : 16.000'</value>
       <value>text: 'limit_percent     : 20.000 (min)'</value>
       <value>text: 'gap_percent       : 4.000 (below limit)'</value>
       <value>text: 'area_gap_um2      : 1.000'</value>

Which bound is the limit is read off the band, the way the decks spell their
rules: ``with_density(0, L)`` is a **min** rule at ``L`` (the window is below
it), ``with_density(L, 1)`` a **max** rule at ``L``, ``without_density(lo,
hi)`` names the bound the window fell outside, and a band open on neither
side reports the nearer bound with a gap of zero. Every percent is the exact
rational of the integers, rounded once to three decimals (half to even); the
reference formats a double, so the last digit can differ where the double was
not exact -- the integers are the contract. ``output(..., notes=None)`` writes
the bare window; ``notes=[...]`` replaces the block (:doc:`report`).

.. seealso::

   :doc:`../commands/density`
      The command table and every option's spelling.
   :doc:`report`
      ``notes=``, and the global density marker built from a deck's scalars.
   :doc:`../api/density`
      The option objects.
   KLayout
      ``Region#with_density`` / ``Region#without_density`` with ``tile_size``,
      ``tile_step``, ``tile_origin``, ``tile_count``, ``tile_boundary`` and
      the padding modes; Davinci keeps the names and adds the per-window
      properties and the notes block the IHP deck writes by hand.
