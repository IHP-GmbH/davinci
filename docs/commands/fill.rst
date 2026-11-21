.. _syntax-15-fill:

Fill
====

:meth:`~davinci.Layer.fill` places a rectangular footprint on a step lattice
wherever it fits inside the receiver's merged region, and hands back the
placements as a polygon layer; :meth:`~davinci.Layer.fill_with_left` adds the
area it could not cover. This page is the reference for the two calls and
their arguments.

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   nwell = layout.read_layer(31, 0)

.. code-block:: python

   m1.fill((0, 0, 2.0, 2.0), hstep=3.0, vstep=3.0, exclude=keepout, margin=0.5)
   placed, left = m1.fill_with_left((0, 0, 2.0, 2.0), hstep=3.0, vstep=3.0)

.. list-table::
   :header-rows: 1

   * - command
     - answers
   * - :meth:`~davinci.Layer.fill` ``(box, hstep=None, vstep=None, origin=None, exclude=None, margin=None, multi=False)``
     - Place a footprint on a step lattice wherever it fits inside.
   * - :meth:`~davinci.Layer.fill_with_left` ``(...)``
     - The same arguments; ``fill``, and the area it could not cover, together.

``box`` is ``(x0, y0, x1, y1)`` in microns -- the fill cell's footprint
**relative to a placement point**. ``hstep``/``vstep`` default to the
footprint's own width and height; a bare number is an axis-aligned step, a
tuple adds skew. ``origin`` is a fixed lattice anchor, or ``None`` for the
reference's auto origin -- anchored per island at its normalized first hull
vertex (lowest y, then lowest x). ``exclude`` is a polygon layer subtracted
from the fillable region. ``margin`` is kept space around a **placed**
footprint: as in the reference it does not constrain where a footprint is
placed; it enlarges the placed boxes for the left-over area and for the next
pass of ``multi``. ``multi=True`` is the reference's ``multi_origin``: it
repeats the auto-origin fill on what remains until no further footprint fits,
and needs ``origin=None``.

The demo's well is a 12 by 4 µm rectangle; a 2 µm cell on a 3 µm pitch fits
four times:

.. doctest::

   >>> cells = nwell.fill((0, 0, 2.0, 2.0), hstep=3.0, vstep=3.0)
   >>> cells.size, cells.lay_type
   (4, 'polygon')
   >>> cells.rectangles().size                  # four 2 x 2 um boxes
   4
   >>> str(cells.bbox)
   '(-1,-4;10,-2)'
   >>> placed, left = nwell.fill_with_left((0, 0, 2.0, 2.0), hstep=3.0, vstep=3.0)
   >>> placed.size, left.size                   # the placements, and the uncovered remainder
   (4, 1)
   >>> str(left.area())                          # 48 um2 of well less four 4 um2 cells
   '32'
   >>> placed, left = nwell.fill_with_left((0, 0, 2.0, 2.0), hstep=3.0, vstep=3.0,
   ...                                     margin=0.5)
   >>> placed.size, str(left.area())            # same placements; each keeps 0.5 um around it
   (4, '19.25')
   >>> nwell.fill((0, 0, 2.0, 2.0), hstep=3.0, vstep=3.0,
   ...            exclude=metal1).size          # the metal keep-out leaves no room
   0
   >>> nwell.fill((0, 0, 2.0, 2.0)).size        # steps default to the footprint: 12 cells
   12

.. note::

   Fill runs on :term:`merged semantics` -- the receiver is merged first, so
   two abutting shapes are one island -- and the answer is a **generated**
   layer: it owns its coordinates and goes through :meth:`~davinci.Layer.output`
   like any other. The receiver can be a read layer, a hierarchical one
   included, or a generated one: a boolean (``nwell - metal1``), a sized
   layer or a selection were each checked on the demo.

.. seealso::

   KLayout DRC: ``Region#fill`` and ``Region#fill_with_left``, with the same
   footprint box, steps, origin and exclusion arguments; the reference's
   ``fill_cell`` form, which places a named cell, has no counterpart because
   Davinci writes markers rather than cells.

   :doc:`/api/layer` -- the full signature; :doc:`output` -- writing the
   placements.
