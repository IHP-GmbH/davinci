.. _syntax-how-to-read-this:

How to read this
================

The rules on this page hold for the entries of this reference, and the entries
do not repeat them; an entry that departs from one says so. This page states
each rule and shows it on a small layout, so
that when an entry says "returns the rows whose area falls in the window" you
already know what a *row*, a *window* and *falls in* mean here.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   via = layout.read_layer(19, 0)
   poly = layout.read_layer(30, 0)

Everything is a ``Layer``
-------------------------

:meth:`davinci.Layout.read_layer` returns a :class:`davinci.Layer`, every
command returns one, and a command's result is a valid receiver for the next.
There is no separate result type to unwrap: a boolean's answer, a selection, an
edge stream and a check's markers are all a :class:`davinci.Layer` (or the C++
route's subclass of it). The commands that answer something else say so:
the measurements of :doc:`measurements` return numbers, the ``split_*`` forms,
:meth:`~davinci.Layer.andnot` and :meth:`~davinci.Layer.fill_with_left` return
tuples, and :meth:`~davinci.Layer.edges` returns columns.

.. doctest::

   >>> isinstance(metal1, davinci.Layer)
   True
   >>> isinstance(metal1.merged().width(0.23), davinci.Layer)
   True
   >>> isinstance(metal1.to_edges(), davinci.Layer)
   True

Four kinds of layer
-------------------

A command accepts some kinds and refuses the others, and the entry says which.
:attr:`davinci.Layer.lay_type` names the kind.

.. list-table::
   :header-rows: 1

   * - kind
     - ``lay_type``
     - holds
     - made by
   * - **polygon**
     - ``"polygon"`` (``"polygon_ref"`` for a selection)
     - closed rings, holes written as a cut line to the outer boundary
     - :meth:`~davinci.Layout.read_layer`, the booleans,
       :meth:`~davinci.Layer.sized`, :meth:`~davinci.Layer.extents`, …
   * - **edge**
     - ``"edge"``
     - directed segments
     - :meth:`~davinci.Layer.to_edges`, :meth:`~davinci.Layer.first_edges`,
       :meth:`~davinci.Layer.centers`, …
   * - **edge pair**
     - ``"edge_pair"``
     - two edges and the space between them
     - every DRC check
   * - **label**
     - ``"text"``
     - text at a point
     - :meth:`~davinci.Layout.read_labels`

.. doctest::

   >>> metal1.lay_type
   'polygon'
   >>> metal1.to_edges().lay_type
   'edge'
   >>> metal1.merged().width(0.23).lay_type
   'edge_pair'
   >>> layout.read_labels(63, 0).lay_type
   'text'

Distances are in microns
------------------------

Lengths, coordinates, sizing distances and window bounds on a length are
numbers in microns (int or float); area bounds are in square microns, angles
in degrees, and ratios and counts have no unit. A length or area bound is
converted to database units (dbu) with the layout's own
:attr:`~davinci._core.Layout.dbu`. The conversion happens once,
exactly: the printed decimal is read as a fraction, multiplied by the dbu and
rounded half away from zero, so ``0.23`` at a 1 nm grid is the integer ``230``,
and the bound a command compares against is that integer.
:meth:`~davinci.Layer.ongrid` takes its grid in microns too.

.. doctest::

   >>> layout.dbu
   1000
   >>> type(layout.dbu).__name__
   'int'

.. note::

   ``dbu`` is an **integer** -- database units per micron -- by design. A float
   dbu would put a float upstream of every coordinate in the run; with an
   integer one, the reader hands out integer coordinates.

Windows take one or two bounds, and the two-bound window is half-open
----------------------------------------------------------------------

A single bound is an **exact** match. Two bounds are ``min <= value < max``,
the reference's own rule, so a shape exactly on the upper bound is out;
``None`` opens an end (``float("inf")`` is accepted for the upper one). A bound is converted to database units once, exactly (a
decimal fraction times the dbu, rounded half away from zero), so
``with_length(50.000001)`` at a 1 nm dbu is the bound ``50000`` and a rule
that means "strictly more than 50 µm" is spelled ``50 + 1 / layout.dbu``.
Every ``with_*`` has a ``without_*`` complement over the same rows.

The fixture stores five metal polygons: four in the top cell, of 2.1, 3.0,
8.0 and 10.0 µm², and a 1.0 µm² square in a child cell that is placed six
times. The demo layer is small, so the C++ route answers on its
placed rows (:doc:`deep_and_flat`), and the filters below see ten polygons,
six of them the 1.0 µm² square:

.. doctest::

   >>> metal1.with_area(1.0).size          # one bound: exactly 1.0 -- the six placed squares
   6
   >>> metal1.with_area(1.0, 8.0).size     # 1.0 <= area < 8.0: six squares, 2.1, 3.0; the 8.0 row is out
   8
   >>> metal1.with_area(1.0, 10.0).size    # now 8.0 is in and 10.0 is out
   9
   >>> metal1.without_area(1.0, 10.0).size # the complement over the same rows
   1

.. note::

   The ratio filters (:ref:`syntax-ratios`) close **both** ends of their
   window, because the reference registers them that way. Every length and
   area window is half-open as above.

A command states how it reads its receiver
-------------------------------------------

Merged semantics is the reference's model, not a convenience, and it is on by
default: a command reads its receiver merged. A geometry builder or a
whole-layer measurement reads the merged region;
:meth:`~davinci.Layer.to_edges` gives the merged boundary and
:meth:`~davinci.Layer.area` counts an overlap once; the selectors, the row
filters, the edge relations and :meth:`~davinci.Layer.with_holes` keep or drop
**merged polygons** by default. For polygon identity,
:meth:`~davinci.Layer.in_` and :meth:`~davinci.Layer.not_in` respect each
operand's own semantics. Apply :meth:`~davinci.Layer.raw` to either operand
to compare its individual drawn rows.
:meth:`~davinci.Layer.join` reads rows as stored. The **distance checks** read
the receiver merged as well. :meth:`~davinci.Layer.raw`
is the documented escape for commands that support unmerged rows.

:meth:`~davinci.Layer.join` is the combiner that deliberately does not merge:
its rows may overlap until a later command applies merged semantics.

.. doctest::

   >>> metal1.join(metal1).size       # concatenation: every row twice
   20
   >>> (metal1 | metal1).size         # union: merged coverage
   10
   >>> metal1.join(metal1).merged().size
   10

The demo layer is small, so the C++ route answers it on its placed
rows: the child cell's square is placed six times and counts six times, so the
five stored metal polygons read as ten (see :doc:`deep_and_flat`).

.. warning::

   A read layer is **never** merged -- :meth:`~davinci.Layout.read_layer`
   hands back the rows as the file stores them -- and a distance check reads
   its receiver merged; a deck that writes ``layer.merged()`` as the receiver
   gets the same answer. A check on a :meth:`~davinci.Layer.raw`
   layer is refused, because the reference measures each raw polygon against
   itself and the others while this engine measures the merged region:

   .. doctest::

      >>> metal1.raw().width(0.23)
      Traceback (most recent call last):
      NotImplementedError: width: the receiver is RAW, ...

Properties, not calls
---------------------

Most of the surface is called; these are read as attributes, without
parentheses:

:attr:`~davinci.Layer.size` :attr:`~davinci.Layer.bbox`
:attr:`~davinci.Layer.props` :attr:`~davinci.Layer.is_ref`
:attr:`~davinci.Layer.valid` :attr:`~davinci.Layer.coord_dtype`
:attr:`~davinci.Layer.lay_type` :attr:`~davinci.Layer.layer`
:attr:`~davinci.Layer.datatype` :attr:`~davinci.Layer.index_ref`
:attr:`~davinci.Layer.net_ids` :attr:`~davinci.Layer.multiplicity`
:attr:`~davinci.Layer.flatness_ratio` :attr:`~davinci.Layer.x`
:attr:`~davinci.Layer.y` :attr:`~davinci.Layer.sizes`

Note that :meth:`~davinci.Layer.is_empty`, :meth:`~davinci.Layer.is_edge_pairs`
and :meth:`~davinci.Layer.is_raw` **are** calls, despite reading like the
others. The split follows how the PDK decks spell them.

.. doctest::

   >>> metal1.size, len(metal1)
   (5, 5)
   >>> metal1.is_empty()
   False
   >>> str(metal1.bbox)
   '(0,-3;18,6)'

Geometry-changing commands return new layers
---------------------------------------------

:meth:`~davinci.Layer.moved`, :meth:`~davinci.Layer.sized`,
:meth:`~davinci.Layer.rotated` return new layers and leave the receiver as it
was. The reference's in-place spellings (:meth:`~davinci.Layer.move`,
:meth:`~davinci.Layer.snap`, :meth:`~davinci.Layer.rotate`, the ``select_*``
family, :meth:`~davinci.Layer.merge_props`) exist under their own names for
deck compatibility and are noted as such -- in this engine they return a new
layer too. :meth:`~davinci.Layer.evaluate` is the exception for properties: it
writes its columns onto the receiver and returns the receiver, or a selection
of it when its program skips rows.

.. doctest::

   >>> shifted = poly.moved(1.0, 0.0)
   >>> str(shifted.bbox)
   '(1.3,-3.5;24,1)'
   >>> str(poly.bbox)                 # the receiver is untouched
   '(0.3,-3.5;23,1)'

.. seealso::

   KLayout's DRC language documents the same rules under its ``Region`` class:
   merged semantics with ``raw`` as the escape, microns as the unit of every
   value, and one-bound-exact / two-bound windows. Two differences are
   deliberate: KLayout's ``input`` hands commands a merged region while this
   engine's :meth:`~davinci.Layout.read_layer` holds the stored rows (a
   command still reads them merged), and KLayout's
   dbu is a float where this engine's is an integer.

   :doc:`../guide/mental_model` for the model behind the rules;
   :doc:`../guide/hierarchical_merge` for which commands merge their output;
   :doc:`../api/layer` for every method's signature.
